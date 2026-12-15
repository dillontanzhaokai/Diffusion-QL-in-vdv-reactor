"""
Shared helper functions used by every entry-point script (02_train.py, 03_evaluate.py, ...).

Everything here is a plain function. The data flow is:

    YAML config file --load_config--> dict of settings
    transitions.npz  --load_dataset--> dict of arrays in the names Wang et al.'s code expects
    settings + data  --build_agent--> the Diffusion-QL (or diffusion BC) agent, UNCHANGED from the paper's code
    agent + data     --train_agent--> trained agent, plus metrics.csv and checkpoints in the run folder

This file replaces the D4RL / MuJoCo parts of the reference main.py. See NOTES.md for the list of
what was removed and why.
"""

import csv
import shutil
from pathlib import Path

import numpy as np
import torch
import yaml

from utils.data_sampler import Data_Sampler     # reference code, unchanged

# The folder this file lives in. All paths in configs are relative to it, so nothing depends on
# where the repo sits on disk (the path has spaces and brackets in it).
ROOT = Path(__file__).resolve().parent


# ----------------------------------------------------------------------------------------------
# Config, seeds, device, run folder
# ----------------------------------------------------------------------------------------------
def load_config(path):
    """Read a YAML experiment config into a dict."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def pick_device():
    """Use the GPU if there is one (Colab / Kaggle), otherwise the CPU (laptop)."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed):
    """Fix every random number generator the training uses, so a run can be repeated."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_run_dir(config, config_path=None):
    """Create results/<name>_seed<seed>/ and put a copy of the config in it."""
    run_dir = ROOT / "results" / f"{config['name']}_seed{config['seed']}"
    run_dir.mkdir(parents=True, exist_ok=True)
    if config_path is not None:
        shutil.copy(config_path, run_dir / "config.yaml")
    else:
        with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(config, f, sort_keys=False)
    return run_dir


# ----------------------------------------------------------------------------------------------
# Environment
# ----------------------------------------------------------------------------------------------
def make_env(env_config):
    """
    Build a reactor environment from the 'env' block of a config, e.g.
        env: {name: abc_cstr, mode: steady, x0: random}
    'name' picks the environment; every other entry is passed to it as an argument.

        abc_cstr   envs/abc_cstr.py      isothermal A -> B -> C, one C_B peak (ours)
        vdv        ../vdv_cstr_env.py    Roy's Van de Vusse variant, two C_B peaks

    Returns (env, module). The module is returned because both files keep their model functions
    and constants (a_to_D, D_to_a, OBS_LO, ...) at file level, and the checks need them.
    """
    import importlib
    import sys

    args = dict(env_config)
    name = args.pop("name")
    if name == "abc_cstr":
        module = importlib.import_module("envs.abc_cstr")
        return module.SeriesCSTREnv(**args), module
    if name == "vdv":
        # Roy's reactor files live in reactor/; make sure Python can import them.
        if str(ROOT / "reactor") not in sys.path:
            sys.path.insert(0, str(ROOT / "reactor"))
        module = importlib.import_module("vdv_cstr_env")
        return module.VanDeVusseBimodalEnv(**args), module
    raise ValueError(f"env name must be 'abc_cstr' or 'vdv', got {name!r}")


# ----------------------------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------------------------
def load_dataset(path, reward_scale=1.0):
    """
    Load our transitions.npz and rename the fields to the ones the reference code expects.

        ours        reference (D4RL names)
        obs         observations
        action      actions
        next_obs    next_observations
        reward      rewards          (multiplied by reward_scale here)
        terminal    terminals        (True = the episode really ended; the target then ignores the future)

    'timeout' rows are NOT terminals: when an episode only stops because time ran out, the
    target still looks ahead from next_obs.
    """
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    with np.load(path) as f:
        raw = {k: f[k] for k in f.files}

    data = {
        "observations": raw["obs"].astype(np.float32),
        "actions": raw["action"].astype(np.float32),
        "next_observations": raw["next_obs"].astype(np.float32),
        "rewards": raw["reward"].astype(np.float32) * float(reward_scale),
        "terminals": raw["terminal"].astype(np.float32),
    }
    n = len(data["rewards"])
    # Shape checks: every array has one row per transition, observations and actions are 2-D.
    assert data["observations"].ndim == 2 and data["actions"].ndim == 2, "obs and action must be (n, dim)"
    assert data["observations"].shape == data["next_observations"].shape
    assert all(len(v) == n for v in data.values()), "all fields need the same number of rows"
    # The diffusion policy clamps actions to [-1, 1]; data outside that range could never be imitated.
    assert np.abs(data["actions"]).max() <= 1.0 + 1e-6, "actions must already be scaled to [-1, 1]"
    return data


# ----------------------------------------------------------------------------------------------
# Agent
# ----------------------------------------------------------------------------------------------
def build_agent(config, state_dim, action_dim, device):
    """
    Build the agent. algo 'ql' = Diffusion-QL, 'bc' = diffusion behaviour cloning (both Wang's
    reference code); 'nn_bc' = NN Gaussian BC, 'cql' = continuous CQL (baselines/gaussian.py);
    'ql_nonoise' = Diffusion-QL sampling without per-step noise (ablations/diffusion_nonoise.py).
    The hyperparameters that the reference main.py looked up in a per-D4RL-task table now come from the config.
    """
    a, total_steps = config["agent"], config["train"]["total_steps"]
    if config["algo"] in ("ql", "ql_nonoise"):
        from agents.ql_diffusion import Diffusion_QL
        if config["algo"] == "ql_nonoise":       # ablation: no noise at the denoising steps (ablations/)
            from ablations.diffusion_nonoise import NoiseFreeDiffusionQL as Diffusion_QL
        return Diffusion_QL(
            state_dim=state_dim, action_dim=action_dim, max_action=1.0, device=device,
            discount=a["discount"], tau=a["tau"], max_q_backup=a["max_q_backup"],
            beta_schedule=a["beta_schedule"], n_timesteps=a["T"], eta=a["eta"],
            lr=a["lr"], lr_decay=a["lr_decay"],
            # the learning-rate schedule (if on) takes one step per logging block, see train_agent
            lr_maxt=max(1, total_steps // config["train"]["log_every"]),
            grad_norm=a["grad_norm"])
    if config["algo"] == "bc":
        from agents.bc_diffusion import Diffusion_BC
        return Diffusion_BC(
            state_dim=state_dim, action_dim=action_dim, max_action=1.0, device=device,
            discount=a["discount"], tau=a["tau"],
            beta_schedule=a["beta_schedule"], n_timesteps=a["T"], lr=a["lr"])
    # The two Gaussian baselines same interface as the agents above.
    if config["algo"] == "nn_bc":
        from baselines.gaussian import GaussianBC
        return GaussianBC(state_dim=state_dim, action_dim=action_dim, device=device, lr=a["lr"])
    if config["algo"] == "cql":
        from baselines.gaussian import CQL
        return CQL(state_dim=state_dim, action_dim=action_dim, device=device,
                   discount=a["discount"], tau=a["tau"], policy_lr=a["policy_lr"], critic_lr=a["critic_lr"],
                   cql_alpha=a["cql_alpha"], cql_n_actions=a["cql_n_actions"], cql_temp=a["cql_temp"])
    raise ValueError(f"algo must be 'ql', 'bc', 'nn_bc' or 'cql', got {config['algo']!r}")


def load_checkpoint(agent, run_dir, step=None, device="cpu"):
    """
    Load the networks saved at one training step into an agent built by build_agent.
    step=None means the last checkpoint in the folder. Returns the step that was loaded.

    The reference save_model stores the policy and the critic only. Its sample_action scores
    candidate actions with the TARGET critic (a slow-moving copy of the critic), which is not
    stored and would otherwise be left at its random starting values. So the target critic is
    filled with the saved critic here. After training the two are practically equal.
    """
    run_dir = Path(run_dir)
    if step is None:
        steps = [int(p.stem.split("_")[1]) for p in run_dir.glob("actor_*.pth")]
        assert steps, f"no checkpoints (actor_<step>.pth) in {run_dir}"
        step = max(steps)
    agent.actor.load_state_dict(torch.load(run_dir / f"actor_{step}.pth", map_location=device))
    if hasattr(agent, "critic"):                 # the BC agent has no critic
        agent.critic.load_state_dict(torch.load(run_dir / f"critic_{step}.pth", map_location=device))
        agent.critic_target.load_state_dict(agent.critic.state_dict())
    return step


def q_stats_on_data(agent, sampler, batch_size=1024):
    """Mean, lowest and highest critic value on a random batch of dataset (state, action) pairs.
    Logged to watch for Q blowing up. The mean can hide this when a few rows have very large
    returns (tracking data), so the two extremes are logged as well."""
    if not hasattr(agent, "critic"):             # the BC agent has no critic
        return {"q_data_mean": float("nan"), "q_data_min": float("nan"), "q_data_max": float("nan")}
    state, action, _, _, _ = sampler.sample(batch_size)
    with torch.no_grad():
        q = agent.critic.q_min(state, action)
    return {"q_data_mean": q.mean().item(), "q_data_min": q.min().item(), "q_data_max": q.max().item()}


def train_agent(agent, data, config, run_dir, device):
    """
    Train on the fixed dataset. Every `log_every` gradient steps: print a line, add a row to
    metrics.csv and (if save_checkpoints) save the networks as actor_<step>.pth / critic_<step>.pth.

    The training itself is agent.train() from the reference code, called in blocks.
    """
    t = config["train"]
    sampler = Data_Sampler(data, device, "no")   # "no" = no D4RL reward tweak; scaling was done in load_dataset
    steps_done, rows = 0, []
    while steps_done < t["total_steps"]:
        block = min(t["log_every"], t["total_steps"] - steps_done)
        losses = agent.train(sampler, iterations=block, batch_size=t["batch_size"])
        steps_done += block

        row = {"step": steps_done,
               "bc_loss": float(np.mean(losses["bc_loss"])),
               "ql_loss": float(np.mean(losses["ql_loss"])),
               "critic_loss": float(np.mean(losses["critic_loss"])),
               **q_stats_on_data(agent, sampler)}
        assert np.isfinite(row["bc_loss"]) and np.isfinite(row["critic_loss"]), "training diverged (NaN/inf loss)"
        rows.append(row)
        print(f"step {row['step']:7d} | bc_loss {row['bc_loss']:.4f} | ql_loss {row['ql_loss']:+.4f} "
              f"| critic_loss {row['critic_loss']:.5f} | Q on data: mean {row['q_data_mean']:+.4f}, "
              f"min {row['q_data_min']:+.2f}, max {row['q_data_max']:+.2f}", flush=True)

        with open(run_dir / "metrics.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(rows)
        if t["save_checkpoints"]:
            agent.save_model(str(run_dir), steps_done)
    return rows
