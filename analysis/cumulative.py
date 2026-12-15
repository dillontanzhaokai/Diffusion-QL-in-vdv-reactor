"""
Shared code for the cumulative-reward figure (fig05_*.py). Not an entry point: the
figure script calls figure() with the measure to accumulate.

Averaging: for each run (method, dataset, training seed) the running sum is taken within
each episode, then averaged over its 20 episodes at every step (one curve per seed); the line is the
mean of the 5 seed curves and the band its 95 % CI (t, 4 dof), step by step.
"""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

import load

TEXT_WIDTH = load.COLUMN_WIDTH                            # final printed width (load.py): 1 column
CHECKPOINT = 50_000
STEP_H = 0.05                                             # one control step = 3 min
DATASETS = ("r15", "r0")
METHOD_COLOURS = {"ql": "#0072B2", "cql": "#009E73", "bc": "#E69F00", "nnbc": "#CC79A7"}   # Okabe-Ito
ZOOM_METHODS = ("ql", "cql")                              # bottom row: the two methods near the PI
PI_FILES = {b: load.ROOT / "results" / "tracking_references" / f"pi_{b}_log.csv"
            for b in ("hot_high", "hot_low", "cold_high", "cold_low")}


def per_step(table, value):
    """Add the per-step value: 'iae' = |next_C_B - setpoint| x 3 min (mol h/L), 'reward' = the reward."""
    if value == "iae":
        return (table["next_C_B"] - table["setpoint"]).abs() * STEP_H
    return table["reward"]


def curves(value, samplers=("noise",), methods=load.METHOD_ORDER):
    """per_seed: one cumulative curve per run (mean over its 20 episodes); summary: mean and CI over
    seeds at every step; pi: the four PI controllers' cumulative curves (mean over the same 20 episodes);
    best_pi: the PI branch with the lowest cost .
    samplers: noise (every method's normal evaluation) and/or nonoise (Diffusion-QL ablation)."""
    df = load.steps()
    d = df[(df["checkpoint"] == CHECKPOINT) & df["sampler"].isin(samplers) & df["method"].isin(methods)].copy()
    assert set(d["method"]) == set(methods) and set(d["sampler"]) == set(samplers)
    d["value"] = per_step(d, value)
    d = d.sort_values(["method", "sampler", "dataset", "train_seed", "episode", "step"])
    d["cumulative"] = d.groupby(["method", "sampler", "dataset", "train_seed", "episode"])["value"].cumsum()
    g = d.groupby(["method", "sampler", "dataset", "train_seed", "step"])
    per_seed = g.agg(n_episodes=("episode", "nunique"), cumulative=("cumulative", "mean")).reset_index()
    assert (per_seed["n_episodes"] == 20).all()
    per_seed.insert(5, "time_end_h", (per_seed["step"] + 1) * STEP_H)
    summary = load.ci_working(per_seed, ["method", "sampler", "dataset", "step"], "cumulative")
    summary.insert(4, "time_end_h", (summary["step"] + 1) * STEP_H)

    pi_rows, pi_cost = [], {}
    for b, f in PI_FILES.items():
        log = pd.read_csv(f).sort_values(["seed", "step"])
        assert log["seed"].nunique() == 20 and len(log) == 2400
        pi_cost[b] = -log["reward"].mean()
        log["cumulative"] = per_step(log, value).groupby(log["seed"]).cumsum()
        c = log.groupby("step")["cumulative"].mean()
        pi_rows.append(pd.DataFrame({"controller": f"PI {b}", "branch": b, "step": c.index,
                                     "time_end_h": (c.index + 1) * STEP_H, "cumulative": c.values}))
    pi = pd.concat(pi_rows, ignore_index=True)
    best_pi = min(pi_cost, key=pi_cost.get)
    pi["best"] = pi["branch"] == best_pi
    return per_seed, summary, pi, best_pi


def figure(value, ylabel, y_sign=1):
    """The 2 x 2 figure: columns r15 | r0; top row all methods and the best PI, bottom row a zoom on
    Diffusion-QL, CQL and the best PI. y_sign = -1 draws the zoomed rows with 0 at the top (rewards)."""
    per_seed, summary, pi, best_pi = curves(value)
    best = pi[pi["best"]]
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH, 5.0), sharex=True, sharey="row", layout="constrained")
    for col, d in enumerate(DATASETS):
        for row, methods in enumerate((load.METHOD_ORDER, ZOOM_METHODS)):
            ax = axes[row, col]
            for t in (2, 4):                              # setpoint changes
                ax.axvline(t, color=load.GREY, lw=0.5, ls=(0, (1, 1.5)), zorder=1)
            for m in methods:
                s = summary[(summary["method"] == m) & (summary["dataset"] == d)]
                t = np.r_[0.0, s["time_end_h"]]
                ax.fill_between(t, np.r_[0.0, s["ci_low"]], np.r_[0.0, s["ci_high"]], color=METHOD_COLOURS[m],
                                alpha=0.2, lw=0, zorder=2)
                ax.plot(t, np.r_[0.0, s["mean"]], color=METHOD_COLOURS[m], lw=1.0, zorder=3)
            ax.plot(np.r_[0.0, best["time_end_h"]], np.r_[0.0, best["cumulative"]], color="black", lw=0.8,
                    ls=(0, (4, 2)), zorder=4)
            letter = "abcd"[2 * row + col]
            tag = "all methods" if row == 0 else "zoom"
            ax.text(0, 1.03, f"$\\mathbf{{({letter})}}$  {d}, {tag}",
                    transform=ax.transAxes, fontsize=load.FS_TITLE, ha="left", va="bottom")
        for row in (0, 1):
            axes[row, 0].set_ylabel(ylabel)
    # y ranges: fitted to what each row draws (CI bands included), 5 % margin, 0 at one end
    for row, methods in enumerate((load.METHOD_ORDER, ZOOM_METHODS)):
        s = summary[summary["method"].isin(methods)]
        ext = max(np.abs(s[["ci_low", "ci_high"]]).max().max(), np.abs(best["cumulative"]).max()) * 1.05
        axes[row, 0].set_ylim((0, ext) if y_sign > 0 else (-ext, 0))
    axes[0, 0].set_xlim(0, 6)
    axes[0, 0].set_xticks([0, 2, 4, 6])
    for a in axes[1]:
        a.set_xlabel("Time (h)")
    handles = [Line2D([], [], color=METHOD_COLOURS[m], lw=1.0, label=load.METHOD_NAMES[m].replace("diffusion", "Diffusion"))
               for m in load.METHOD_ORDER]
    handles.append(Line2D([], [], color="black", lw=0.8, ls=(0, (4, 2)), label=f"Best PI ({best_pi.replace('_', ' ')})"))
    fig.legend(handles=handles, loc="outside upper center", ncol=3, handlelength=2.0, columnspacing=1.0)

    # ---- sheets
    order = {**{m: i for i, m in enumerate(load.METHOD_ORDER)}, "r15": 0, "r0": 1}
    key = lambda c: c.map(order) if c.name in ("method", "dataset") else c
    per_seed = per_seed.sort_values(["dataset", "method", "train_seed", "step"], key=key).reset_index(drop=True)
    summary = summary.sort_values(["dataset", "method", "step"], key=key).reset_index(drop=True)
    end = summary[summary["step"] == 119].drop(columns=["step"]).reset_index(drop=True)
    pi_end = pi[pi["step"] == 119][["controller", "branch", "cumulative", "best"]].reset_index(drop=True)
    sheets = {"per_seed": per_seed, "summary": summary, "end_of_episode": end, "references": pi, "references_end": pi_end}
    return fig, sheets, best_pi, end, pi_end
