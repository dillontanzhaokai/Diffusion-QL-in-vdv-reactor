"""
Offline-RL dataset generator for the Van de Vusse reactor: closed-loop setpoint-tracking data
=============================================================================================
    python 01_generate_datasets.py dataset_configs/vdv_track_4pi_r0.yaml
    python 01_generate_datasets.py dataset_configs/vdv_track_4pi_r15.yaml

Runs "behaviour policies" (simulated plant operators) on VanDeVusseBimodalEnv in dynamic mode and
logs one row per 3-min step. Episodes run to their time limit (timeout=True on the last row,
terminal never). The output is read unchanged by 02_train.py, via common.load_dataset():

    datasets/<name>/transitions.npz                the transitions
    datasets/<name>/settings.json                  everything needed to reproduce the file, plus
                                                   per-behaviour tracking metrics and coverage
    datasets/<name>/dataset.png                    one example episode per behaviour, and the actions

A config file names the dataset, the environment options, the number of episodes and the operators:

    name: vdv_track_tied_four_points
    seed: 0
    n_episodes: 200
    env: {mode: dynamic, task: tracking, x0: transient, n_steps: 120, setpoint_hold: 2.0}
    behaviours:
      - {name: hot_low_pi, share: 0.25, kind: pi, branch: hot_low, noise_std: 0.02}
      - ...

Behaviour kinds (one per episode, assigned in exact shares):
    pi       a vdv_control.PIController on one of the four operating points (branch: cold_low,
             cold_high, hot_low, hot_high), SIMC-tuned with lam = 1, plus
             truncated action noise (the valve's imprecision, unseen by the controller)
    hold     open loop: the operating-point action for the current setpoint, no feedback
    aprbs    random levels held for 1 to max_hold steps (excitation for coverage)
    uniform  a fresh random action every step
settings.json also records a recommended discount of 0.99 per step (about a 5-h look-ahead: the
cool regime takes 1-2 h to settle, so 0.95 would hide it).

Steady-mode (one-step bandit) datasets were removed from this generator on 28 Nov 2026; the last
version that made them is commit 9c8a03a. The environment's own steady mode is unchanged.

Design choices are explained where they are made (search for "CHOICE").
Needs numpy, scipy, gymnasium, pyyaml, matplotlib. Tests: tests/test_vdv_dataset.py and
tests/test_vdv_tracking.py.
"""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "reactor"))       # the reactor model files live in reactor/

import vdv_cstr_env as E                        # noqa: E402
import vdv_control as C                         # noqa: E402
import vdv_model as M                           # noqa: E402

DEFAULT_OUT = ROOT / "datasets"
GENERATOR_VERSION = 1


# --------------------------------------------------------------------------------------------
# Helpers: noise, exact shares, provenance
# --------------------------------------------------------------------------------------------
def truncated_normal(rng, mean, std, lo=-1.0, hi=1.0):
    """A normal draw redrawn until it lands in [lo, hi].
    CHOICE: redraw rather than clip. Clipping piles every out-of-range draw onto exactly -1 or +1,
    an artificial cluster of actions that a policy would learn as if an operator had chosen it."""
    if std == 0:
        return float(np.clip(mean, lo, hi))
    while True:
        x = rng.normal(mean, std)
        if lo <= x <= hi:
            return float(x)


def exact_counts(shares, n):
    """Split n rows between behaviours in the given shares, exactly (largest remainder).
    CHOICE: exact counts rather than drawing each row's behaviour at random. With a 90/10 mix of
    10,000 rows, random draws give the minority anywhere from about 940 to 1,060 rows; the size of
    the minority mode is what the critic learns from, so it should be what the config says."""
    shares = np.asarray(shares, float)
    if np.any(shares < 0) or abs(shares.sum() - 1.0) > 1e-9:
        raise ValueError(f"behaviour shares must be non-negative and add up to 1, got {shares.tolist()}")
    raw = shares * n
    counts = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - counts))[: n - counts.sum()]:
        counts[i] += 1
    return counts


def git_info():
    """Commit hash of the repository and whether the model or env files have uncommitted changes."""
    def run(*args):
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True).stdout.strip()
    try:
        commit = run("rev-parse", "HEAD") or None
        dirty = bool(run("status", "--porcelain", "--", "reactor/vdv_model.py", "reactor/vdv_cstr_env.py", "reactor/vdv_control.py", Path(__file__).name))
    except OSError:
        commit, dirty = None, None
    return {"commit": commit, "model_or_env_uncommitted_changes": dirty}


def content_hash(arrays):
    """SHA-256 of the array contents, in a fixed order.
    CHOICE: hash the arrays, not the .npz file, because the zip container stores file times and
    would give a different hash for identical data."""
    h = hashlib.sha256()
    for k in sorted(arrays):
        a = np.ascontiguousarray(arrays[k])
        h.update(k.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


# ============================================================================================
# Dynamic mode: closed-loop control datasets (task = "tracking" or "max_cb")
# ============================================================================================
RECOMMENDED_DISCOUNT = 0.99   # per 3-min step: about a 5-h look-ahead; the cool regime takes 1-2 h


def env_arguments_dynamic(config):
    """VanDeVusseBimodalEnv arguments for a dynamic config. Defaults: tracking task, transient
    starts (so the data covers states between operating points), 120 steps (6 h: three 2-h
    setpoints, the env's default setpoint_hold)."""
    args = dict(config.get("env", {}))
    if args.get("mode", "dynamic") != "dynamic":
        raise ValueError("env.mode must be 'dynamic' here")
    return {"task": "tracking", "x0": "transient", "n_steps": 120, **args, "mode": "dynamic"}


# A class because a behaviour may have memory within an episode (a PI loop, a held random level).
class DynamicBehaviour:
    """One simulated operator for dynamic mode.
    kind  pi      a vdv_control.PIController on `branch` (SIMC, lam = 1, designed from plant
                  experiments; id_noise: true (default) / false switches their measurement
                  noise), plus action noise
          hold    open-loop: the operating-point action of `branch` for the current setpoint
                  (no feedback), plus action noise
          aprbs   amplitude-modulated random steps: a uniform random action held for a random
                  1 to max_hold steps (standard excitation signal for identification)
          uniform a fresh uniform random action every step
    noise_std     Gaussian noise on the scaled action, truncated to [-1, 1] (default 0)"""

    def __init__(self, spec):
        self.spec, self.kind = spec, spec["kind"]
        self.noise = float(spec.get("noise_std", 0.0))
        if self.kind == "pi":
            if "tuning" in spec:
                raise ValueError("'tuning' was removed: the PI uses SIMC's lam = 1 only; delete the key")
            self.pi = C.PIController(spec["branch"], id_noise=spec.get("id_noise", True))
        elif self.kind == "hold":
            if spec["branch"] not in C.BRANCHES:
                raise ValueError(f"branch must be one of {C.BRANCHES}")
        elif self.kind not in ("aprbs", "uniform"):
            raise ValueError(f"dynamic behaviour kind must be pi, hold, aprbs or uniform, got {self.kind!r}")

    def reset(self, env, obs, rng):
        self.env, self.rng = env, rng
        if self.kind == "pi":
            self.pi.reset(env, obs)
        self.level, self.left = 0.0, 0

    def act(self, obs):
        if self.kind == "pi":
            a = self.pi.act(obs)
        elif self.kind == "hold":
            sp = float(self.env.obs_to_physical(obs)[3])
            a = C.local_model(self.env.params, self.env.TK, round(sp, 4), self.spec["branch"])[0]
        elif self.kind == "aprbs":
            if self.left == 0:
                self.level = float(self.rng.uniform(-1.0, 1.0))
                self.left = int(self.rng.integers(1, int(self.spec.get("max_hold", 10)) + 1))
            self.left -= 1
            a = self.level
        else:
            a = float(self.rng.uniform(-1.0, 1.0))
        # CHOICE: the noise is the operator's imprecision on top of the controller output; a PI
        # controller does not see it, as on a real plant where the valve does not do exactly
        # what the controller asked.
        return truncated_normal(self.rng, a, self.noise) if self.noise > 0 else float(np.clip(a, -1, 1))


def generate_dynamic(config):
    """Build a dynamic dataset. Returns (arrays, summary, env settings); writes nothing."""
    env_args = env_arguments_dynamic(config)
    env = E.VanDeVusseBimodalEnv(**env_args)
    if env.manipulate_TK:
        raise ValueError("dynamic datasets are 1-MV (dilution rate) for now")
    specs = config["behaviours"]
    names = [b["name"] for b in specs]
    if len(set(names)) != len(names):
        raise ValueError(f"behaviour names must be unique, got {names}")
    behaviours = [DynamicBehaviour(b) for b in specs]
    n_ep = int(config["n_episodes"])
    counts = exact_counts([b["share"] for b in specs], n_ep)
    s_order, s_action = np.random.SeedSequence(int(config["seed"])).spawn(2)
    rng_order, rng_action = np.random.default_rng(s_order), np.random.default_rng(s_action)
    episode_behaviour = rng_order.permutation(np.repeat(np.arange(len(specs)), counts))

    cols = {k: [] for k in ("obs", "action", "action_requested", "reward", "next_obs", "terminal", "timeout",
                            "D", "setpoint", "true_state", "next_true_state", "behaviour_id", "episode_id", "t")}
    per_episode = []
    for ep in range(n_ep):
        b = behaviours[episode_behaviour[ep]]
        obs, info0 = env.reset(seed=int(config["seed"]) + ep)
        b.reset(env, obs, rng_action)
        state, done, t, log = info0["state"], False, 0, {"cb": [], "sp": [], "a": [], "r": []}
        while not done:
            a_req = b.act(obs)
            next_obs, r, term, trunc, info = env.step([a_req])
            for k, v in (("obs", obs), ("action", [info["action_applied"]]), ("action_requested", [a_req]),
                         ("reward", r), ("next_obs", next_obs), ("terminal", term), ("timeout", trunc),
                         ("D", info["D"]), ("setpoint", info.get("setpoint", np.nan)), ("true_state", state),
                         ("next_true_state", info["state"]), ("behaviour_id", episode_behaviour[ep]),
                         ("episode_id", ep), ("t", t)):
                cols[k].append(v)
            log["cb"].append(info["state"][1]); log["sp"].append(info.get("setpoint", np.nan))
            log["a"].append(info["action_applied"]); log["r"].append(r)
            obs, state, t, done = next_obs, info["state"], t + 1, term or trunc
        m = (C.tracking_metrics(np.array(log["cb"]), np.array(log["sp"]), np.array(log["a"]), env.dt)
             if env.tracking else {})
        per_episode.append({"behaviour": names[episode_behaviour[ep]], "mean_reward": float(np.mean(log["r"])), **m})

    f32 = ("obs", "action", "action_requested", "reward", "next_obs", "D", "setpoint", "true_state", "next_true_state")
    ints = {"behaviour_id": np.int16, "episode_id": np.int32, "t": np.int16}
    arrays = {k: np.asarray(v, np.float32 if k in f32 else ints.get(k, bool)) for k, v in cols.items()}
    check_dynamic(arrays, env, counts, n_ep)
    summary = summarise_dynamic(arrays, env, names, counts, per_episode)
    # What each PI learned from its plant experiments (a0 at the nominal setpoint, fitted model,
    # noise level), so a dataset records the controller that produced it.
    summary["pi_identification"] = {n: {"branch": b.pi.branch, "nominal_setpoint": C.NOMINAL_SETPOINT,
                                        "Kc": b.pi.Kc, "tau_I": b.pi.tau_i, **b.pi.identification}
                                    for n, b in zip(names, behaviours) if b.kind == "pi" and hasattr(b.pi, "Kc")}
    return arrays, summary, env.settings


def check_dynamic(arrays, env, counts, n_ep):
    """Fail loudly if the dataset is not what it claims to be."""
    n = len(arrays["reward"])
    assert n == n_ep * env.n_steps, "every episode runs to its time limit"
    assert arrays["obs"].shape == arrays["next_obs"].shape == (n, env.n_obs)
    assert arrays["action"].shape == (n, 1) and np.all(np.abs(arrays["action"]) <= 1.0)
    assert not arrays["terminal"].any(), "dynamic mode never terminates: episodes end by time limit"
    assert arrays["timeout"].sum() == n_ep and np.all(arrays["t"][arrays["timeout"]] == env.n_steps - 1)
    assert np.array_equal(np.bincount(arrays["behaviour_id"][arrays["t"] == 0], minlength=len(counts)), counts)
    # Within an episode, each row's next_obs is the next row's obs (no gaps, no shuffling).
    same_ep = arrays["episode_id"][1:] == arrays["episode_id"][:-1]
    if env.obs_noise == 0:
        assert np.allclose(arrays["next_obs"][:-1][same_ep], arrays["obs"][1:][same_ep])
    assert np.allclose(arrays["next_true_state"][:-1][same_ep], arrays["true_state"][1:][same_ep], rtol=1e-6)
    # The logged reward follows from the logged state and setpoint (no move penalty here).
    if env.tracking and env.move_penalty == 0:
        want = -((arrays["next_true_state"][:, 1].astype(float) - arrays["setpoint"]) / env.error_scale) ** 2
        assert np.allclose(arrays["reward"], want, rtol=1e-4, atol=1e-5), "reward does not match the tracking formula"
    assert np.isfinite(arrays["obs"]).all() and np.isfinite(arrays["reward"]).all()


def summarise_dynamic(arrays, env, names, counts, per_episode):
    """Per-behaviour quality and coverage, printed and saved in settings.json."""
    a, T = arrays["action"][:, 0], arrays["next_true_state"][:, 2]
    lims = {b: C.branch_limits(env.params, env.TK, b) for b in C.BRANCHES}
    on_branch = {b: float(np.mean((a >= lo) & (a <= hi))) for b, (lo, hi) in lims.items()}
    per = {}
    for i, name in enumerate(names):
        eps = [e for e in per_episode if e["behaviour"] == name]
        keys = [k for k in eps[0] if k != "behaviour"] if eps else []
        per[name] = {"episodes": int(counts[i]),
                     **{k: (float(np.nanmean(v)) if np.isfinite(v).any() else float("nan"))
                        for k in keys for v in [np.array([e[k] for e in eps], float)]}}
    return {"rows": int(len(a)), "episodes": int(sum(counts)), "steps_per_episode": env.n_steps,
            "recommended_discount": RECOMMENDED_DISCOUNT, "behaviours": per,
            "coverage": {"actions_on_branch": on_branch, "cool_regime_T_below_370K": float(np.mean(T < 370)),
                         "hot_regime_T_above_395K": float(np.mean(T > 395))},
            "rewards": {"mean": float(arrays["reward"].mean()), "min": float(arrays["reward"].min())}}


def save_dynamic(config, arrays, summary, env_settings, out_root):
    folder = Path(out_root) / config["name"]
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "transitions.npz", **arrays)
    import gymnasium, scipy  # noqa: E401  (versions only)
    settings = {
        "name": config["name"], "generator": Path(__file__).name, "generator_version": GENERATOR_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        # The block 03_evaluate.py reads to recreate the same environment.
        "env": {"name": "vdv", **env_arguments_dynamic(config)},
        "config": config, "env_settings": env_settings, "git": git_info(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__, "gymnasium": gymnasium.__version__},
        "content_sha256": content_hash(arrays),
        "columns": {k: [str(v.dtype), list(v.shape)] for k, v in arrays.items()},
        "summary": summary,
    }
    (folder / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    plot_dynamic(folder / "dataset.png", config["name"], arrays, summary, env_settings)
    return folder


def plot_dynamic(path, name, arrays, summary, env_settings):
    """One example episode per behaviour (C_B against setpoint), and where each behaviour's
    actions fall relative to the four branches."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eba913", "#835de5", "#e5508a", "#38a8c4", "#8a6d3b"]
    surface, ink2, muted, grid = "#fcfcfb", "#52514e", "#898781", "#e1e0d9"
    plt.rcParams.update({"figure.facecolor": surface, "axes.facecolor": surface, "axes.edgecolor": "#c3c2b7",
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": grid, "axes.labelcolor": ink2, "xtick.color": muted,
                         "ytick.color": muted, "font.size": 9.5, "axes.titlelocation": "left"})
    names = list(summary["behaviours"])
    tracking = env_settings.get("task") == "tracking"
    fig, (ax, axh) = plt.subplots(2, 1, figsize=(9.5, 7), gridspec_kw={"height_ratios": [1.6, 1]})
    dt = env_settings["dt"]
    for i, bname in enumerate(names):
        eps = np.unique(arrays["episode_id"][arrays["behaviour_id"] == i])
        if not len(eps):
            continue
        m = arrays["episode_id"] == eps[0]
        t = (arrays["t"][m] + 1) * dt
        # Tracking: plot the error, since each episode has its own setpoint schedule.
        y = arrays["next_true_state"][m, 1] - (arrays["setpoint"][m] if tracking else 0.0)
        ax.plot(t, y, color=colors[i % len(colors)], lw=1.3,
                label=f"{bname}: mean reward {summary['behaviours'][bname]['mean_reward']:.3f}")
    if tracking:
        ax.axhline(0.0, color=ink2, lw=1, ls="--")
    ax.set_xlabel("time (h)")
    ax.set_ylabel("C_B - setpoint (mol/L)" if tracking else "C_B (mol/L)")
    ax.set_title(f"{name}: one example episode per behaviour" + (" (tracking error)" if tracking else ""), fontsize=11)
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    bins = np.linspace(-1, 1, 101)
    for i, bname in enumerate(names):
        axh.hist(arrays["action"][arrays["behaviour_id"] == i, 0], bins=bins, color=colors[i % len(colors)], alpha=0.6, label=bname)
    p = M.make_params()
    (dc, _), (dh, _) = M.optima(env_settings["TK"], p)
    dv, _ = M.valley(env_settings["TK"], p)
    for d, lab in ((dc, "cold peak"), (dv, "valley"), (dh, "hot peak")):
        x = float(E.D_to_a(d))
        axh.axvline(x, color=muted, lw=1, ls=":")
        axh.text(x, axh.get_ylim()[1] * 0.95, lab, ha="center", va="top", fontsize=8, color=ink2,
                 bbox=dict(boxstyle="round,pad=0.2", fc=surface, ec="none"))
    axh.set_xlabel("scaled action (branches: cold_low | cold peak | cold_high | valley | hot_low | hot peak | hot_high)")
    axh.set_ylabel("rows")
    axh.legend(loc="upper left", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main_dynamic(config, out):
    arrays, summary, env_settings = generate_dynamic(config)
    folder = save_dynamic(config, arrays, summary, env_settings, out)
    print(f"{config['name']}: {summary['episodes']} episodes x {summary['steps_per_episode']} steps "
          f"= {summary['rows']} rows -> {folder}")
    for bname, info in summary["behaviours"].items():
        extra = (f" | IAE {info['IAE']:.3f} | settled {info['settled']:.0%}" if "IAE" in info else "")
        print(f"   {bname:22s} {info['episodes']:4d} episodes | mean reward {info['mean_reward']:8.3f}{extra}")
    on = summary["coverage"]["actions_on_branch"]
    print("   actions on branch: " + ", ".join(f"{b} {v:.0%}" for b, v in on.items())
          + f" | recommended discount {summary['recommended_discount']}")



def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n")[0])
    parser.add_argument("configs", nargs="+", help="one or more dataset config files (YAML)")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="folder for datasets (default: datasets/)")
    args = parser.parse_args(argv)
    for path in args.configs:
        config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        main_dynamic(config, args.out)       # env_arguments_dynamic rejects any mode but dynamic
if __name__ == "__main__":
    sys.exit(main())
