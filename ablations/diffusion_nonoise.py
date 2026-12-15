"""
Ablation: Wang's Diffusion-QL with NO noise added at the denoising steps (Dillon, 3 Dec 2026).

Wang's sampler (agents/diffusion.py, Diffusion.p_sample) moves the action one step back from noise
by taking the network's predicted mean and adding fresh Gaussian noise at every step except the last:

    return model_mean + nonzero_mask * (0.5 * model_log_variance).exp() * noise

Here every step returns model_mean only. The starting point x_T is still random (p_sample_loop is
unchanged), so actions stay random through x_T alone. The networks and their weights are exactly
Wang's, so the checkpoints of the Phase C runs load unchanged; only how actions are drawn changes.

Used at evaluation only (03_evaluate.py --sampler nonoise). If this agent were trained, the change would
also reach the policy's Q term (self.actor(state)) and the critic's target (self.ema_model(next_state)).
"""

import copy

from agents.diffusion import Diffusion
from agents.ql_diffusion import Diffusion_QL


# A class because it must BE a Diffusion (same networks, buffers and sample() method) with one
# method changed; a subclass changes just that method and keeps everything else Wang's.
class NoiseFreeDiffusion(Diffusion):
    """Wang's Diffusion with the per-step noise removed from the reverse (denoising) process."""

    def p_sample(self, x, t, s):
        model_mean, _, _ = self.p_mean_variance(x=x, t=t, s=s)
        return model_mean


# A class because the evaluation code expects Wang's agent object (actor, critic, sample_action);
# this one is Wang's Diffusion_QL with its actor swapped for the noise-free one.
class NoiseFreeDiffusionQL(Diffusion_QL):
    """Wang's Diffusion_QL whose actor (and its slow copy) sample without per-step noise."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        old = self.actor
        # Same network object (self.model), same noise schedule; only p_sample differs.
        self.actor = NoiseFreeDiffusion(state_dim=old.state_dim, action_dim=old.action_dim, model=self.model,
                                        max_action=old.max_action, beta_schedule=kwargs["beta_schedule"],
                                        n_timesteps=kwargs["n_timesteps"]).to(kwargs["device"])
        assert all(a is b for a, b in zip(self.actor.parameters(), old.parameters())), "actor networks differ"
        self.ema_model = copy.deepcopy(self.actor)  # Wang's slow copy of the actor, now noise-free too
