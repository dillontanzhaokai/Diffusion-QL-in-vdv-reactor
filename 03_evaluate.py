"""
Test a trained policy on the reactor simulator.

    python 03_evaluate.py --run results/abc_steady_peak_ql_seed0
    python 03_evaluate.py --run results/abc_steady_peak_ql_seed0 --step 3000 --episodes 200
    python 03_evaluate.py --run results/vdv_track_4pi_r15_ql_seed0 --pick raw      (tracking, raw samples)
    python 03_evaluate.py --run results/vdv_track_4pi_r15_ql_seed0 --sampler nonoise
        (ablation: the same networks, no noise at the denoising steps; ablations/diffusion_nonoise.py;
         files get _nonoise, so nothing of the normal evaluation is overwritten)

Reads the run's config, finds which reactor its dataset came from (the settings.json saved next
to the dataset), loads a checkpoint (the last one unless --step is given) and runs the policy
on that reactor for a number of episodes. Actions are chosen exactly as the reference code does
it (agent.sample_action): for Diffusion-QL, draw 50 candidates and pick one with probability
proportional to exp(Q); for diffusion BC, one sample. --pick raw uses one policy sample without
the critic's pick (Diffusion-QL only), to separate what the policy learned from the critic filter.

Printed, and saved in the run folder as eval_step<step>.json (eval_step<step>_raw.json for raw):
    mean reward per step, compared with the dataset's own mean reward
    steady mode     the best constant action and the share of actions within 2 % of it
    tracking task   Roy's tracking metrics (IAE, settled segments, effort), the share of steps on
                    each of the four operating-point branches and in each temperature regime,
                    branch switches per episode, and each dataset behaviour's mean reward.
                    Diffusion-QL: the critic check (below).

Tracking also saves eval_step<step>_log.csv (eval_step<step>_raw_log.csv for raw): one row per step of
the evaluation episodes, in physical units. state (C_A, C_B, T) and setpoint as the policy saw them ->
action -> reward and next state (so reward = -((next_C_B - setpoint) / 0.1)^2). time_h is the start of
the step; D is the dilution rate the action gives; branch is the operating-point band of the action.

Critic check (tracking, Diffusion-QL): a few extra episodes are run for 700 steps instead of 240.
The setpoint schedule of the first 240 steps is identical to the normal episode with the same
seed (checked). At each of those first 240 steps the critic's Q(state, action taken) is compared
with the discounted return that actually followed; with at least 460 steps left, the part of the
return that is cut off is below 1 % (0.99^460).

Figure eval_step<step>.png:
    steady mode     where the policy's actions fall, against the dataset's actions and the true
                    reward curve; for Diffusion-QL also the critic's Q(action)
    tracking task   an example episode (C_B against setpoint; action on the branch bands), the
                    action histogram against the dataset's, and the critic check (Diffusion-QL)
    other dynamic   the actions used, and the mean reward at each time step of the episode
"""

import argparse
import csv
import json
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                            # draw to a file, no window needed
import matplotlib.pyplot as plt
import numpy as np
import torch

import common

warnings.filterwarnings("ignore", message="Implicit dimension choice")    # a harmless warning from the reference sample_action

parser = argparse.ArgumentParser()
parser.add_argument("--run", required=True, help="a run folder under results/")
parser.add_argument("--step", type=int, default=None, help="which checkpoint (default: the last)")
parser.add_argument("--episodes", type=int, default=None, help="default: 500 in steady mode, 20 for tracking, 10 otherwise")
parser.add_argument("--pick", choices=["reference", "raw"], default="reference",
                    help="reference = the agent's own sample_action; raw = one policy sample (Diffusion-QL only)")
parser.add_argument("--critic-episodes", type=int, default=5, help="tracking, Diffusion-QL: 700-step episodes for the critic check (0 = skip)")
parser.add_argument("--sampler", choices=["reference", "nonoise"], default="reference",
                    help="nonoise = ablation: no noise at the denoising steps (Diffusion-QL only; files get _nonoise)")
args = parser.parse_args()

run_dir = Path(args.run) if Path(args.run).is_absolute() else common.ROOT / args.run
config = common.load_config(run_dir / "config.yaml")
device = common.pick_device()
if args.pick == "raw" and config["algo"] != "ql":
    raise SystemExit("--pick raw is for Diffusion-QL; diffusion BC already uses one raw sample")
if args.sampler == "nonoise":                    # the same trained networks, drawn without per-step noise
    if config["algo"] != "ql":
        raise SystemExit("--sampler nonoise is for Diffusion-QL")
    config = dict(config, algo="ql_nonoise")

# Which reactor? The dataset folder holds the settings it was generated with.
dataset_path = common.ROOT / config["dataset"]
with open(dataset_path.parent / "settings.json", encoding="utf-8") as f:
    dataset_settings = json.load(f)
env_config = dataset_settings["env"]
steady = env_config["mode"] == "steady"
env, module = common.make_env(env_config)
tracking = getattr(env, "tracking", False)      # only Roy's reactor has a tracking task
n_episodes = args.episodes or (500 if steady else 20 if tracking else 10)

agent = common.build_agent(config, state_dim=env.observation_space.shape[0], action_dim=1, device=device)
step = common.load_checkpoint(agent, run_dir, args.step, device)
suffix = ("_raw" if args.pick == "raw" else "") + ("_nonoise" if args.sampler == "nonoise" else "")


# ---------------------------------------------------------------------------------------------
# Run the policy
# ---------------------------------------------------------------------------------------------
def choose_action(obs):
    """The policy's action for one observation, by the chosen rule (see --pick)."""
    if args.pick == "raw":
        with torch.no_grad():
            state = torch.as_tensor(np.asarray(obs).reshape(1, -1), dtype=torch.float32, device=device)
            return float(agent.actor.sample(state)[0, 0])
    return float(agent.sample_action(obs)[0])


def run_policy_episode(environment, seed):
    """One episode; returns per-step arrays: obs (before the step), action, reward, C_B, setpoint, T."""
    obs, _ = environment.reset(seed=seed)
    log = {k: [] for k in ("obs", "action", "reward", "cb", "sp", "T", "next_state", "D")}
    done = False
    while not done:
        action = choose_action(obs)
        log["obs"].append(obs)
        obs, reward, terminated, truncated, info = environment.step([action])
        done = terminated or truncated
        log["action"].append(action)
        log["reward"].append(reward)
        log["cb"].append(info["state"][1])
        log["T"].append(info["state"][2])
        log["sp"].append(info.get("setpoint", np.nan))
        log["next_state"].append(info["state"])
        log["D"].append(info.get("D", np.nan))
    return {k: np.array(v) for k, v in log.items()}


common.set_seed(config["seed"])                  # the policy's sampling is random; fix it
t0 = time.perf_counter()
# Seeds from 100,000: start states (and setpoint schedules) not used when generating the dataset.
episodes = [run_policy_episode(env, 100_000 + e) for e in range(n_episodes)]
seconds = time.perf_counter() - t0
actions = np.concatenate([e["action"] for e in episodes])
rewards = np.array([e["reward"] for e in episodes])          # (episodes, steps per episode)
episode_means = rewards.mean(axis=1)

with np.load(dataset_path) as f:
    data_actions, data_rewards = f["action"].ravel(), f["reward"]

summary = {"run": run_dir.name, "algo": config["algo"], "step": step, "pick": args.pick, "sampler": args.sampler, "episodes": n_episodes,
           "mean_reward_per_step": float(np.mean(episode_means)),
           "std_across_episodes": float(np.std(episode_means)),
           "dataset_mean_reward": float(data_rewards.mean()),
           "action_mean": float(actions.mean()), "action_std": float(actions.std()),
           "seconds_per_action": seconds / len(actions)}

# ---------------------------------------------------------------------------------------------
# Steady mode: compare with the true reward curve
# ---------------------------------------------------------------------------------------------
if steady:
    grid = np.linspace(-1, 1, 401)
    curve = []
    for a in grid:                               # the true reward of every action, from the simulator itself
        env.reset(seed=0)
        curve.append(env.step([a])[1])
    curve = np.array(curve)
    summary["best_constant_action"] = float(grid[curve.argmax()])
    summary["best_reward"] = float(curve.max())
    summary["share_within_2pct_of_best"] = float(np.mean(rewards >= 0.98 * curve.max()))
    summary["reward_as_fraction_of_best"] = summary["mean_reward_per_step"] / summary["best_reward"]

# ---------------------------------------------------------------------------------------------
# Tracking: tracking metrics, which operating point the policy uses, and the critic check
# ---------------------------------------------------------------------------------------------
if tracking:
    import vdv_control as C                      # Roy's file in reactor/ (make_env put it on the path)

    limits = {b: C.branch_limits(env.params, env.TK, b) for b in C.BRANCHES}

    def branch_of(a):
        """Which operating-point branch a scaled action lies on ('none' = within 0.02 of a peak)."""
        for b, (lo, hi) in limits.items():
            if lo <= a <= hi:
                return b
        return "none"

    per_episode = []
    for e in episodes:
        labels = [branch_of(a) for a in e["action"]]
        on_branch = [b for b in labels if b != "none"]
        per_episode.append({
            **C.tracking_metrics(e["cb"], e["sp"], e["action"], env.dt),
            "mean_reward": float(e["reward"].mean()),
            # A switch = the action moves to a different branch (steps near a peak are skipped).
            "branch_switches": int(sum(a != b for a, b in zip(on_branch[:-1], on_branch[1:]))),
            **{f"share_{b}": float(np.mean([x == b for x in labels])) for b in (*C.BRANCHES, "none")},
            # Regime from the reactor temperature after the step (cool branch ~356 K, hot ~402 K).
            "share_T_hot_above_395K": float(np.mean(e["T"] > 395)),
            "share_T_cool_below_370K": float(np.mean(e["T"] < 370)),
        })
    for k in per_episode[0]:
        v = np.array([p[k] for p in per_episode], float)
        summary[k] = float(np.nanmean(v))
        summary[k + "_std"] = float(np.nanstd(v))
    summary["per_episode"] = [{"seed": 100_000 + i, "start_T": float(e["T"][0]), **p}
                              for i, (e, p) in enumerate(zip(episodes, per_episode))]
    summary["dataset_behaviours_mean_reward"] ={b: v["mean_reward"] for b, v in dataset_settings["summary"]["behaviours"].items()}

    # Step log: one row per step, so that later figures and measures need no new simulation.
    with open(run_dir / f"eval_step{step}{suffix}_log.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "step", "time_h", "C_A", "C_B", "T", "setpoint", "action", "D", "reward",
                         "next_C_A", "next_C_B", "next_T", "branch"])
        for i, e in enumerate(episodes):
            states = env.obs_to_physical(e["obs"])          # columns C_A, C_B, T, setpoint
            for k in range(len(e["action"])):
                numbers = [k * env.dt, *states[k, :3], e["sp"][k], e["action"][k], e["D"][k], e["reward"][k],
                           *e["next_state"][k]]
                writer.writerow([100_000 + i, k, *(f"{x:.8g}" for x in numbers), branch_of(e["action"][k])])

    critic_check = None
    if hasattr(agent, "critic") and args.critic_episodes > 0:
        long_env, _ = common.make_env({**env_config, "n_steps": 700})
        gamma, keep = config["agent"]["discount"], env.n_steps
        q_pred, g_true = [], []
        for e in range(args.critic_episodes):
            ep = run_policy_episode(long_env, 100_000 + e)
            if e < n_episodes:                   # same seed must give the same first 240 setpoints
                assert np.allclose(ep["sp"][:keep], episodes[e]["sp"]), "long episode has a different setpoint schedule"
            g, G = 0.0, np.zeros(len(ep["reward"]))
            for t in range(len(G) - 1, -1, -1):  # discounted return that followed each step
                g = ep["reward"][t] + gamma * g
                G[t] = g
            with torch.no_grad():
                s = torch.as_tensor(ep["obs"][:keep], dtype=torch.float32, device=device)
                a = torch.as_tensor(ep["action"][:keep].reshape(-1, 1), dtype=torch.float32, device=device)
                q = agent.critic.q_min(s, a).cpu().numpy().ravel() / config["reward_scale"]
            q_pred.append(q)
            g_true.append(G[:keep])
        q_pred, g_true = np.concatenate(q_pred), np.concatenate(g_true)
        critic_check = {"episodes": args.critic_episodes, "steps_per_episode_compared": keep,
                        "true_return_mean": float(g_true.mean()), "critic_Q_mean": float(q_pred.mean()),
                        "bias_Q_minus_true": float(np.mean(q_pred - g_true)),
                        "rmse": float(np.sqrt(np.mean((q_pred - g_true) ** 2))),
                        "correlation": float(np.corrcoef(q_pred, g_true)[0, 1])}
        summary["critic_check"] = critic_check

with open(run_dir / f"eval_step{step}{suffix}.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

# ---------------------------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------------------------
bins = np.linspace(-1, 1, 81)
if steady:
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.hist(data_actions, bins=bins, density=True, alpha=0.35, color="grey", label="dataset actions")
    ax.hist(actions, bins=bins, density=True, alpha=0.6, color="tab:red", label="policy actions")
    ax.set(xlabel="scaled action", ylabel="density", title=f"{run_dir.name}, step {step}")
    ax2 = ax.twinx()
    ax2.plot(grid, curve, "k-", lw=1.5, label="true reward (steady-state C_B)")
    if hasattr(agent, "critic"):
        obs, _ = env.reset(seed=100_000)
        with torch.no_grad():
            state = torch.as_tensor(np.tile(obs, (len(grid), 1)), dtype=torch.float32, device=device)
            q = agent.critic.q_min(state, torch.as_tensor(grid, dtype=torch.float32, device=device).reshape(-1, 1))
        ax2.plot(grid, q.cpu().numpy().ravel() / config["reward_scale"], "b--", lw=1.2, label="critic Q(action)")
    ax2.set_ylabel("reward / Q (mol/L)")
    ax.legend(loc="upper left", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)
elif tracking:
    # Colours: the validated categorical order used in Roy's dataset plots; text stays in ink.
    blue, orange, green, yellow, purple = "#2a78d6", "#eb6834", "#1baf7a", "#eba913", "#835de5"
    ink, muted, grid_c = "#52514e", "#898781", "#e1e0d9"
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": grid_c, "axes.labelcolor": ink, "xtick.color": muted, "ytick.color": muted,
                         "font.size": 9, "axes.titlelocation": "left"})
    fig, axs = plt.subplots(2, 2, figsize=(12, 7.5))
    e0, hours = episodes[0], (np.arange(env.n_steps) + 1) * env.dt
    ax = axs[0, 0]
    ax.plot(hours, e0["sp"], color=ink, lw=1.2, ls="--", label="setpoint")
    ax.plot(hours, e0["cb"], color=blue, lw=1.6, label="C_B")
    ax.set(xlabel="time (h)", ylabel="C_B (mol/L)", title=f"example episode (seed 100000): mean reward {e0['reward'].mean():.3f}")
    ax.legend(frameon=False, fontsize=8)
    ax = axs[0, 1]
    for (b, (lo, hi)), c in zip(limits.items(), (blue, orange, green, yellow)):
        ax.axhspan(lo, hi, color=c, alpha=0.15, lw=0)
        ax.text(hours[-1], (lo + hi) / 2, b, ha="right", va="center", fontsize=8, color=ink)
    ax.plot(hours, e0["action"], color=ink, lw=1.2)
    ax.set(xlabel="time (h)", ylabel="scaled action", ylim=(-1.05, 1.05), title="action, on the four branch bands")
    ax = axs[1, 0]
    ax.hist(data_actions, bins=bins, density=True, color=muted, alpha=0.45, label="dataset actions")
    ax.hist(actions, bins=bins, density=True, color=purple, alpha=0.75, label=f"policy actions ({n_episodes} episodes)")
    ax.set(xlabel="scaled action", ylabel="density", title="where the actions fall")
    ax.legend(frameon=False, fontsize=8)
    ax = axs[1, 1]
    if critic_check is not None:
        ax.plot(g_true, q_pred, ".", ms=3, alpha=0.4, color=blue)
        lo, hi = min(g_true.min(), q_pred.min()), max(g_true.max(), q_pred.max())
        ax.plot([lo, hi], [lo, hi], color=ink, lw=1, ls="--", label="Q = true return")
        ax.set(xlabel="true discounted return that followed", ylabel="critic Q(state, action)",
               title=f"critic check: bias {critic_check['bias_Q_minus_true']:+.1f}, corr {critic_check['correlation']:.2f}")
        ax.legend(frameon=False, fontsize=8)
    else:
        names = [*C.BRANCHES, "none"]
        ax.bar(names, [summary[f"share_{b}"] for b in names], color=[blue, orange, green, yellow, muted], width=0.6)
        ax.set(ylabel="share of steps", title="share of steps on each branch")
    fig.suptitle(f"{run_dir.name}, step {step}, pick: {args.pick}", x=0.01, ha="left", fontsize=11)
else:
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax.hist(data_actions, bins=bins, density=True, alpha=0.35, color="grey", label="dataset actions")
    ax.hist(actions, bins=bins, density=True, alpha=0.6, color="tab:red", label="policy actions")
    ax.set(xlabel="scaled action", ylabel="density", title=f"{run_dir.name}, step {step}")
    ax.legend(fontsize=8)
    ax2.plot(rewards.mean(axis=0))
    ax2.set(xlabel="time step in the episode", ylabel="mean reward (C_B, mol/L)", title="reward through the episode")
fig.tight_layout()
fig.savefig(run_dir / f"eval_step{step}{suffix}.png", dpi=130)

# ---------------------------------------------------------------------------------------------
# Print
# ---------------------------------------------------------------------------------------------
print(f"{run_dir.name} ({config['algo']}, pick {args.pick}), checkpoint at step {step}, {n_episodes} episodes on "
      f"{env_config['name']} ({env_config['mode']} mode{', tracking' if tracking else ''}), {summary['seconds_per_action'] * 1000:.0f} ms per action")
print(f"  mean reward per step   {summary['mean_reward_per_step']:.4f}  (std across episodes {summary['std_across_episodes']:.4f})")
print(f"  dataset mean reward    {summary['dataset_mean_reward']:.4f}")
if steady:
    print(f"  best constant action   {summary['best_reward']:.4f}  at action {summary['best_constant_action']:+.3f}")
    print(f"  policy / best          {summary['reward_as_fraction_of_best']:.1%}")
    print(f"  actions within 2% of the best reward: {summary['share_within_2pct_of_best']:.1%}")
if tracking:
    print(f"  IAE {summary['IAE']:.3f} | settled {summary['settled']:.0%} | effort {summary['effort']:.2f} | "
          f"branch switches per episode {summary['branch_switches']:.1f}")
    print("  share of steps: " + ", ".join(f"{b} {summary['share_' + b]:.0%}" for b in (*C.BRANCHES, "none"))
          + f" | T > 395 K {summary['share_T_hot_above_395K']:.0%}, T < 370 K {summary['share_T_cool_below_370K']:.0%}")
    print("  dataset behaviours: " + ", ".join(f"{b} {v:.3f}" for b, v in summary["dataset_behaviours_mean_reward"].items()))
    if critic_check is not None:
        print(f"  critic check ({critic_check['episodes']} x 700-step episodes): Q mean {critic_check['critic_Q_mean']:.1f} "
              f"vs true return {critic_check['true_return_mean']:.1f} | bias {critic_check['bias_Q_minus_true']:+.1f} | "
              f"RMSE {critic_check['rmse']:.1f} | corr {critic_check['correlation']:.2f}")
print(f"  policy actions: mean {summary['action_mean']:+.3f}, std {summary['action_std']:.3f}")
print(f"  saved eval_step{step}{suffix}.json and eval_step{step}{suffix}.png{' and the step log' if tracking else ''} in {run_dir}")
