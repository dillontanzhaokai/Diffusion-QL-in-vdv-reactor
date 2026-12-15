"""
The two standard baselines: NN (Gaussian) behaviour cloning and continuous CQL.

Both use ONE Gaussian per state for the policy (squashed by tanh into [-1, 1]). That is the point
of the comparison: a single Gaussian cannot represent two separate good actions at the same
state, so it either averages them or picks one. Diffusion-QL's policy can represent both.

    GaussianBC   imitation only: maximise the likelihood of the dataset actions.
    CQL          Conservative Q-Learning (Kumar et al. 2020, arXiv 2006.04779): soft actor-critic
                 plus a penalty that pushes Q down on actions outside the data and up on dataset
                 actions, so the policy is not drawn to actions the critic has never seen.

Source: written for this project, following the algorithm and default settings of CORL's
single-file continuous CQL (github.com/tinkoff-ai/CORL, algorithms/offline/cql.py, Apache License
2.0), which itself follows young-geng/CQL. CORL's code was read, not copied. Its D4RL, logging
and Lagrange options are left out (the Lagrange version is used only for AntMaze in CORL).
Settings that come from CORL's defaults: policy lr 3e-5, critic lr 3e-4, tau 0.005, cql_alpha 10,
10 sampled actions per kind, temperature 1, importance sampling on, automatic entropy tuning with
target entropy -action_dim, no entropy in the target, log_std clamped to [-20, 2] with a learnable
multiplier (1) and offset (-1), 3 hidden layers.

Same interface as Wang's agents in agents/, so 02_train.py, common.train_agent, common.load_checkpoint
and 03_evaluate.py work unchanged: train(sampler, iterations, batch_size) returns lists of losses
under bc_loss / ql_loss / critic_loss; sample_action(state) returns a numpy action; save_model
writes actor_<step>.pth (and critic_<step>.pth); CQL has .critic (with q_min) and .critic_target.

Action at evaluation: tanh of the Gaussian mean (deterministic), as in CORL.
"""

import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LOG_STD_MIN, LOG_STD_MAX = -20.0, 2.0
EDGE = 1e-4      # dataset actions are kept 1e-4 inside +-1: atanh(+-1) is infinite


def mlp(in_dim, out_dim, hidden=256, n_hidden=3):
    """A ReLU network. Hidden layers: orthogonal weights; last layer: small weights, so the
    first outputs (Q values, Gaussian means) start near zero."""
    layers, d = [], in_dim
    for _ in range(n_hidden):
        lin = nn.Linear(d, hidden)
        nn.init.orthogonal_(lin.weight, gain=math.sqrt(2))
        nn.init.zeros_(lin.bias)
        layers += [lin, nn.ReLU()]
        d = hidden
    last = nn.Linear(d, out_dim)
    nn.init.xavier_uniform_(last.weight, gain=1e-2)
    nn.init.zeros_(last.bias)
    return nn.Sequential(*layers, last)


def tanh_log_det(u):
    """log |d tanh(u) / du| = log(1 - tanh(u)^2), in a form that stays finite for large |u|."""
    return 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))


# A class because PyTorch networks are classes: it holds the weights of the policy network.
class TanhGaussianActor(nn.Module):
    """Policy: a Gaussian over u, and the action a = tanh(u) in [-1, 1]."""

    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = mlp(state_dim, 2 * action_dim)          # outputs [mean, raw log_std]
        self.log_std_multiplier = nn.Parameter(torch.tensor(1.0))
        self.log_std_offset = nn.Parameter(torch.tensor(-1.0))

    def mean_and_log_std(self, state):
        mean, raw = self.net(state).chunk(2, dim=-1)
        log_std = (self.log_std_multiplier * raw + self.log_std_offset).clamp(LOG_STD_MIN, LOG_STD_MAX)
        return mean, log_std

    def rsample(self, state):
        """A random action (differentiable: the reparameterisation trick) and its log-probability."""
        mean, log_std = self.mean_and_log_std(state)
        u = mean + log_std.exp() * torch.randn_like(mean)
        log_prob = (torch.distributions.Normal(mean, log_std.exp()).log_prob(u) - tanh_log_det(u)).sum(-1)
        return torch.tanh(u), log_prob

    def log_prob(self, state, action):
        """Log-probability of given (dataset) actions."""
        mean, log_std = self.mean_and_log_std(state)
        u = torch.atanh(action.clamp(-1 + EDGE, 1 - EDGE))
        return (torch.distributions.Normal(mean, log_std.exp()).log_prob(u) - tanh_log_det(u)).sum(-1)

    def deterministic(self, state):
        """The action used at evaluation: tanh of the mean."""
        return torch.tanh(self.mean_and_log_std(state)[0])

    def sample(self, state):
        """One random action per state (same name as the diffusion policy's method)."""
        return self.rsample(state)[0]


# A class because PyTorch networks are classes: it holds the two Q networks.
class TwinCritic(nn.Module):
    """Two independent Q networks; the smaller of the two is used to limit over-estimation."""

    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.q1_model = mlp(state_dim + action_dim, 1)
        self.q2_model = mlp(state_dim + action_dim, 1)

    def forward(self, state, action):
        x = torch.cat([state, action], dim=-1)
        return self.q1_model(x), self.q2_model(x)

    def q_min(self, state, action):
        q1, q2 = self.forward(state, action)
        return torch.min(q1, q2)


def _action_numpy(actor, state, device):
    with torch.no_grad():
        s = torch.as_tensor(np.asarray(state).reshape(1, -1), dtype=torch.float32, device=device)
        return actor.deterministic(s).cpu().numpy().flatten()


# A class because the training code expects an agent object with train / sample_action / save_model.
class GaussianBC:
    """NN (Gaussian) behaviour cloning: maximise log pi(a_data | s). No critic."""

    def __init__(self, state_dim, action_dim, device, lr=3e-4):
        self.device = device
        self.actor = TanhGaussianActor(state_dim, action_dim).to(device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)

    def train(self, replay_buffer, iterations, batch_size=256, log_writer=None):
        metric = {"bc_loss": [], "ql_loss": [], "critic_loss": []}
        for _ in range(iterations):
            state, action, _, _, _ = replay_buffer.sample(batch_size)
            loss = -self.actor.log_prob(state, action).mean()      # negative log-likelihood
            self.actor_optimizer.zero_grad()
            loss.backward()
            self.actor_optimizer.step()
            metric["bc_loss"].append(loss.item())
            metric["ql_loss"].append(0.0)
            metric["critic_loss"].append(0.0)
        return metric

    def sample_action(self, state):
        return _action_numpy(self.actor, state, self.device)

    def save_model(self, dir, id=None):
        torch.save(self.actor.state_dict(), f"{dir}/actor_{id}.pth" if id is not None else f"{dir}/actor.pth")


# A class because the training code expects an agent object with train / sample_action / save_model.
class CQL:
    """Continuous CQL (non-Lagrange), as in CORL's defaults. Logged per step:
    bc_loss      -log pi(a_data | s): how far the policy is from the data (diagnostic only)
    ql_loss      the policy loss, alpha log pi - Q
    critic_loss  TD error of both critics + cql_alpha x conservative penalty"""

    def __init__(self, state_dim, action_dim, device, discount=0.99, tau=0.005, policy_lr=3e-5,
                 critic_lr=3e-4, cql_alpha=10.0, cql_n_actions=10, cql_temp=1.0):
        self.device, self.action_dim = device, action_dim
        self.discount, self.tau = discount, tau
        self.cql_alpha, self.n_actions, self.temp = cql_alpha, cql_n_actions, cql_temp
        self.actor = TanhGaussianActor(state_dim, action_dim).to(device)
        self.critic = TwinCritic(state_dim, action_dim).to(device)
        self.critic_target = copy.deepcopy(self.critic)
        self.log_alpha = torch.zeros(1, device=device, requires_grad=True)   # entropy weight, tuned
        self.target_entropy = -float(action_dim)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=policy_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=policy_lr)

    def conservative_penalty(self, state, next_state, q1_data, q2_data):
        """For each critic: logsumexp of Q over sampled actions (uniform random, policy at s, policy
        at s'), each corrected by its sampling density, minus Q on the dataset action."""
        b, n, d = state.shape[0], self.n_actions, self.action_dim
        s_rep = state.repeat_interleave(n, dim=0)
        s2_rep = next_state.repeat_interleave(n, dim=0)
        with torch.no_grad():
            a_rand = torch.empty(b * n, d, device=self.device).uniform_(-1.0, 1.0)
            a_cur, logp_cur = self.actor.rsample(s_rep)
            a_next, logp_next = self.actor.rsample(s2_rep)
        log_uniform = d * math.log(0.5)                    # density of a uniform action on [-1, 1]^d
        penalties = []
        for i, q_data in enumerate((q1_data, q2_data)):
            q_rand, q_cur, q_next = (self.critic(s_rep, a)[i].view(b, n) for a in (a_rand, a_cur, a_next))
            stacked = torch.cat([q_rand - log_uniform, q_next - logp_next.view(b, n),
                                 q_cur - logp_cur.view(b, n)], dim=1)
            lse = self.temp * torch.logsumexp(stacked / self.temp, dim=1)
            penalties.append((lse - q_data.view(b)).mean())
        return penalties

    def train(self, replay_buffer, iterations, batch_size=256, log_writer=None):
        metric = {"bc_loss": [], "ql_loss": [], "critic_loss": []}
        for _ in range(iterations):
            state, action, next_state, reward, not_done = replay_buffer.sample(batch_size)

            # 1. entropy weight alpha (keeps the policy's entropy near the target)
            new_action, log_pi = self.actor.rsample(state)
            alpha_loss = -(self.log_alpha * (log_pi + self.target_entropy).detach()).mean()
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
            alpha = self.log_alpha.exp().detach()

            # 2. policy: high Q, with an entropy bonus
            policy_loss = (alpha * log_pi - self.critic.q_min(state, new_action).view(-1)).mean()
            self.actor_optimizer.zero_grad()
            policy_loss.backward()
            self.actor_optimizer.step()

            # 3. critics: TD error + conservative penalty
            with torch.no_grad():
                next_action, _ = self.actor.rsample(next_state)
                target_q = reward + not_done * self.discount * self.critic_target.q_min(next_state, next_action)
            q1, q2 = self.critic(state, action)
            td_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
            pen1, pen2 = self.conservative_penalty(state, next_state, q1, q2)
            critic_loss = td_loss + self.cql_alpha * (pen1 + pen2)
            self.critic_optimizer.zero_grad()      # also clears the gradients step 2 left in the critic
            critic_loss.backward()
            self.critic_optimizer.step()

            # 4. slow-moving target critic
            with torch.no_grad():
                for p, tp in zip(self.critic.parameters(), self.critic_target.parameters()):
                    tp.mul_(1 - self.tau).add_(self.tau * p)

            with torch.no_grad():
                bc = -self.actor.log_prob(state, action).mean().item()
            metric["bc_loss"].append(bc)
            metric["ql_loss"].append(policy_loss.item())
            metric["critic_loss"].append(critic_loss.item())
        return metric

    def sample_action(self, state):
        return _action_numpy(self.actor, state, self.device)

    def save_model(self, dir, id=None):
        tag = f"_{id}" if id is not None else ""
        torch.save(self.actor.state_dict(), f"{dir}/actor{tag}.pth")
        torch.save(self.critic.state_dict(), f"{dir}/critic{tag}.pth")
