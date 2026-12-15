"""
Shared code for paper Figure 8: C_B against time in ONE evaluation episode (100000, a hot start) for three policies, all 5 training seeds, 50,000 training steps:
Diffusion-QL with its normal sampler, Diffusion-QL without the denoising noise, and CQL.
Not an entry point: fig08_episode_seeds_overlaid_ql_cql.py calls these functions.
"""

import numpy as np
import pandas as pd

import load

TEXT_WIDTH = load.COLUMN_WIDTH                            # final printed width (load.py): 1 column
PAGE_WIDTH = 7.2                                          # full page width (Dillon, 6 Dec)
EPISODE, CHECKPOINT = 100_000, 50_000
STEP_H = 0.05                                             # one control step = 3 min
Y_PAD = 0.08
DATASETS = ("r15", "r0")
# policy key -> (method, sampler, panel name)
POLICIES = {"ql_noise": ("ql", "noise", "Diffusion-QL, normal sampler"),
            "ql_nonoise": ("ql", "nonoise", "Diffusion-QL, no denoising noise"),
            "cql": ("cql", "noise", "CQL")}
SHORT = {"ql_noise": "Normal", "ql_nonoise": "No noise", "cql": "CQL"}     # panel titles; full names in captions
SEED_COLOURS = ("#000000", "#E69F00", "#009E73", "#CC79A7", "#56B4E9")   # Okabe-Ito, seeds 0-4;
# not the dataset colours (blue / vermillion)
SETPOINT_STYLE = dict(color="black", lw=0.7, ls=(0, (4, 2)))


def runs(datasets=DATASETS):
    """Every step of episode EPISODE for the three policies, both datasets, 5 seeds (one row per step)."""
    df = load.steps()
    parts = []
    for key, (method, sampler, _) in POLICIES.items():
        p = df[(df["method"] == method) & (df["sampler"] == sampler) & (df["checkpoint"] == CHECKPOINT)
               & (df["episode"] == EPISODE) & df["dataset"].isin(datasets)].copy()
        p.insert(0, "policy", key)
        parts.append(p)
    run = pd.concat(parts, ignore_index=True)
    assert len(run) == len(POLICIES) * len(datasets) * 5 * 120, "expected 3 policies x datasets x 5 seeds x 120 steps"
    run["time_end_h"] = run["time_h"] + STEP_H            # next_C_B is the state at the end of the step
    run["error"] = run["next_C_B"] - run["setpoint"]
    assert np.allclose(run.loc[run["step"] == 0, "C_B"], run.loc[run["step"] == 0, "C_B"].iloc[0])
    return run


START_UP_H = 0.5                                          # the y range ignores C_B before this time (start-up)


def y_range(run):
    """One y range: C_B from START_UP_H on and the setpoints, padded, rounded outward to 0.01 mol/L.
    The start-up transient (overshoots and dips up to about +-0.15 mol/L) runs off the scale, so the
    steady offsets stay readable."""
    late = run.loc[run["time_end_h"] > START_UP_H, "next_C_B"]
    lo = min(late.min(), run["setpoint"].min())
    hi = max(late.max(), run["setpoint"].max())
    pad = Y_PAD * (hi - lo)
    return np.floor((lo - pad) * 100) / 100, np.ceil((hi + pad) * 100) / 100


def draw_setpoint(ax, ep):
    ax.step(np.r_[ep["time_h"], 6.0], np.r_[ep["setpoint"], ep["setpoint"].iloc[-1]], where="post",
            zorder=2, **SETPOINT_STYLE)


def draw_c_b(ax, ep, colour, lw=0.9):
    """C_B at t = 0, then at the end of each step."""
    ax.plot(np.r_[0.0, ep["time_end_h"]], np.r_[ep["C_B"].iloc[0], ep["next_C_B"]], color=colour, lw=lw, zorder=3)


def mark_start(ax, c_b0, lo, hi, fontsize=load.FS_NOTE):
    """Arrow and value for an initial C_B below or above the y range."""
    if lo <= c_b0 <= hi:
        return
    edge = lo if c_b0 < lo else hi
    ax.annotate(f"{c_b0:.2f} at t = 0", xy=(0.02, edge), xytext=(0.25, edge + (0.15 if edge == lo else -0.15) * (hi - lo)),
                fontsize=fontsize, color=load.GREY, ha="left", va="center",
                arrowprops=dict(arrowstyle="->", color=load.GREY, lw=0.5, shrinkA=1, shrinkB=0))


def sheets(run):
    """steps: every plotted step; per_run: one row per policy, dataset and seed (mean reward, mean
    |error|, smoothness after 1 h)."""
    order = {**{k: i for i, k in enumerate(POLICIES)}, "r15": 0, "r0": 1}
    key = lambda c: c.map(order) if c.name in ("policy", "dataset") else c
    steps = run[["policy", "method", "sampler", "dataset", "train_seed", "episode", "step", "time_h", "time_end_h",
                 "T", "setpoint", "C_B", "next_C_B", "error", "action", "D", "reward", "branch"]].copy()
    steps.insert(1, "policy_name", steps["policy"].map({k: v[2] for k, v in POLICIES.items()}))
    steps = steps.sort_values(["dataset", "policy", "train_seed", "step"], key=key).reset_index(drop=True)
    rows = []
    for (pol, d, s), ep in run.groupby(["policy", "dataset", "train_seed"]):
        ep = ep.sort_values("step")
        late = ep.loc[ep["time_h"] >= 1]
        rows.append({"policy": pol, "policy_name": POLICIES[pol][2], "dataset": d, "train_seed": s,
                     "mean_reward": ep["reward"].mean(), "mean_abs_error": ep["error"].abs().mean(),
                     "mean_error_after_1h": late["error"].mean(),
                     "mean_abs_dCB_after_1h": np.abs(np.diff(late["next_C_B"])).mean()})
    per_run = pd.DataFrame(rows).sort_values(["dataset", "policy", "train_seed"], key=key).reset_index(drop=True)
    return {"steps": steps, "per_run": per_run}


NOTES_COMMON = f"""
SOURCES
  MainTrajectoryLogs/ql_<dataset>_seed<s>_ep{EPISODE}_step{CHECKPOINT}_noise.csv    Diffusion-QL, normal sampler
  MainTrajectoryLogs/ql_<dataset>_seed<s>_ep{EPISODE}_step{CHECKPOINT}_nonoise.csv  Diffusion-QL, same networks,
                                                                          no noise in the denoising steps
  MainTrajectoryLogs/cql_<dataset>_seed<s>_ep{EPISODE}_step{CHECKPOINT}_noise.csv   CQL (deterministic actor mean)
  Episode {EPISODE} (environment seed; the same hot start and setpoints for every run), training seeds 0-4.
  Single episodes: no averaging and no confidence intervals.

HOW IT IS DRAWN
  Coloured line: C_B at t = 0 (C_B of step 0), then next_C_B at the end of each 3-min step (time_end_h).
  Dashed black staircase: the setpoint in force from time_h of each step.
  All panels share the same axes: y fitted to C_B from {START_UP_H} h on and the setpoints in all panels, {Y_PAD:.0%}
  margin, rounded outward to 0.01 mol/L. The start-up (initial C_B and the overshoots and dips of the first
  {START_UP_H * 60:.0f} min) runs off the scale; the full values are in sheet steps.

SHEET steps  (every plotted step)
  policy, policy_name   ql_noise / ql_nonoise / cql and the panel name; method, sampler as in the file names
  dataset, train_seed   r15 / r0 and training seed 0-4
  step         control step 0-119; time_h = start time (h); time_end_h = time_h + 0.05 (x of the C_B point)
  T, C_B       temperature (K) and C_B (mol/L) at the start of the step; setpoint (mol/L)
  next_C_B     C_B at the end of the step (the line); error = next_C_B - setpoint (mol/L)
  action, D    scaled action in [-1, 1] and the dilution rate (1/h); reward = -(error / 0.1)^2; branch

SHEET per_run  (one row per policy, dataset and seed)
  mean_reward              mean reward per step over the 120 steps
  mean_abs_error           mean |next_C_B - setpoint| over the 120 steps (mol/L)
  mean_error_after_1h      mean signed error from 1 h on (mol/L): the steady offset (+ = above the setpoint)
  mean_abs_dCB_after_1h    mean |change in next_C_B from one step to the next| from 1 h on (mol/L; lower = smoother)
"""
