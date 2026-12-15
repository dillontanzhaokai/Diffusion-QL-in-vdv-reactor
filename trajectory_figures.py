"""
Helper (not an entry point): trajectory figures, used by review_trajectories.py, so that every
trajectory is drawn the same way.

results/trajectories/ (flat; one pair of figures per method, dataset, checkpoint and episode):
    <method>_<r15|r0>_step<NNNNN>_ep<seed>_<hotstart|coldstart>.png
        4 panels, the 5 training seeds overlaid: C_B (setpoint, ±2 % band), scaled action (branch
        bands), T, cumulative reward. Each training seed has its own colour (SEED_COLOURS), the same
        in every panel and in the _seeds figure (Dillon, 8 Dec)
    <same>_seeds.png
        C_B against the setpoint, one panel per training seed, with that seed's cost, in that seed's colour
results/trajectory_comparisons/ (flat; one quantity per figure, 2 x 2 grid):
    methods_<r15|r0>_ep<seed>_<hotstart|coldstart>_<C_B|action|T>.png         4 methods at step 50,000
    checkpoints_ql_<r15|r0>_ep<seed>_<hotstart|coldstart>_<C_B|action|T>.png   Diffusion-QL at 4 steps

hotstart / coldstart = the reactor temperature at the START of the episode (cold: 100010-13, 100019),
not where it ends. Axis limits: C_B, action and T are the same in every figure; cumulative reward
(undiscounted sum of the reward from the start, = -(steps so far) x mean cost) is the same within a
method, because its size differs by over 10 times between methods. Figures are not committed to git.
"""

import csv
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common

sys.path.insert(0, str(common.ROOT))             # Roy's files are in the repo root
import vdv_control as C                          # noqa: E402

COLD = (10, 11, 12, 13, 19)                      # cold-start episodes (index into the 20; seed = 100000 + index)
COMPARE_EPISODES = (0, 10)                       # first hot and first cold start, fixed, not chosen by result
QUANTITIES = ("C_B", "action", "T")              # the quantities of the comparison grids
VALLEY = (-0.220, 0.588)                         # as printed by summarise_tracking.py
YLIM = {"C_B": (0, 1.45), "action": (-1.05, 1.05), "T": (325, 425)}
YLABEL = {"C_B": "C_B (mol/L)", "action": "scaled action", "T": "T (K)"}
COLUMN = {"C_B": "next_C_B", "action": "action", "T": "next_T"}
RESULTS = common.ROOT / "results"
SINGLE = RESULTS / "trajectories"
COMPARE = RESULTS / "trajectory_comparisons"

_settings = json.loads((common.ROOT / "datasets" / "vdv_track_4pi_r15" / "settings.json").read_text(encoding="utf-8"))["env"]
_env, _ = common.make_env(_settings)
DT, N_STEPS = _env.dt, _env.n_steps
LIMITS = {b: C.branch_limits(_env.params, _env.TK, b) for b in C.BRANCHES}
HOURS = (np.arange(N_STEPS) + 1) * DT            # end of each step (C_B, T and the reward are after the step)

# Colours: one categorical order, fixed; text stays in ink. Seeds blue in the comparison grids, setpoint ink.
BLUE, ORANGE, INK, MUTED, GRID, SURFACE = "#2a78d6", "#eb6834", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
# One colour per training seed 0-4 in results/trajectories/ (Dillon, 8 Dec), fixed by seed number so that
# seed 2 is the same green in every figure. matplotlib's first five categorical colours ("tab10").
SEED_COLOURS = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd")
BAND = {"cold_low": "#2a78d6", "cold_high": "#eb6834", "hot_low": "#1baf7a", "hot_high": "#eba913"}
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
                     "text.color": INK, "font.size": 9, "axes.titlelocation": "left"})


def short(group):
    """vdv_track_4pi_r15 -> r15"""
    return group.split("_")[-1]


def start_tag(e):
    return "coldstart" if e in COLD else "hotstart"


def episode_name(e):
    return f"ep{100000 + e}_{start_tag(e)}"


def reward_floor(method):
    """Lowest cumulative reward over every saved step log of a method (all checkpoints, datasets,
    seeds and episodes), rounded down to 2 significant figures: one reward axis for the whole method."""
    lowest = 0.0
    for path in RESULTS.glob(f"vdv_track_4pi_r*_{method}_seed*/eval_step*_log.csv"):
        with open(path, newline="", encoding="utf-8") as f:
            reward = np.array([float(r["reward"]) for r in csv.DictReader(f)]).reshape(-1, N_STEPS)
        lowest = min(lowest, reward.cumsum(axis=1).min())
    k = 10 ** (np.floor(np.log10(-lowest)) - 1)
    return -float(np.ceil(-lowest / k) * k)


def _hour_lines(ax):
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for h in (2, 4):                             # setpoint changes
        ax.axvline(h, color=MUTED, lw=0.8, ls=":")
    ax.set(xlim=(-0.1, 6.1), xticks=range(7))


def _setpoint(ax, sp):
    ax.fill_between(HOURS, 0.98 * sp, 1.02 * sp, color=MUTED, alpha=0.3, lw=0, step="pre", label="±2 % band")
    ax.step(HOURS, sp, color=INK, lw=1.2, ls="--", where="pre", label="setpoint")


def draw(ax, quantity, ls, e, seeds=None):
    """One quantity of episode e on ax, one line per log in ls (the training seeds).
    seeds: the training seed of each log; given, each line takes its seed's colour (SEED_COLOURS) and its
    own legend entry; not given (comparison grids), every line is blue."""
    if quantity == "C_B":
        _setpoint(ax, ls[0]["setpoint"][e])
    if quantity == "action":
        for b, (lo, hi) in LIMITS.items():       # band edges cut at the valley, which is labelled separately
            lo, hi = (max(lo, VALLEY[1]) if b == "hot_low" else lo), (min(hi, VALLEY[0]) if b == "cold_high" else hi)
            ax.axhspan(lo, hi, color=BAND[b], alpha=0.16, lw=0)
            ax.text(1.01, (lo + hi) / 2, b, transform=ax.get_yaxis_transform(), fontsize=7, va="center")
        ax.text(1.01, sum(VALLEY) / 2, "valley", transform=ax.get_yaxis_transform(), fontsize=7, va="center")
    for i, l in enumerate(ls):
        if seeds is None:
            colour, label = BLUE, ("training seeds" if i == 0 else None)
        else:
            colour, label = SEED_COLOURS[seeds[i]], f"seed {seeds[i]}"
        if quantity == "action":                 # held for the whole step: drawn from the start of the step
            ax.step(HOURS - DT, l["action"][e], color=colour, lw=1, alpha=0.8, where="post", label=label)
        elif quantity == "reward":
            ax.plot(HOURS, np.cumsum(l["reward"][e]), color=colour, lw=1.1, alpha=0.8, label=label)
        else:
            ax.plot(HOURS, l[COLUMN[quantity]][e], color=colour, lw=1.1, alpha=0.8, label=label)
    if quantity in YLIM:
        ax.set_ylim(YLIM[quantity])
    _hour_lines(ax)


def cost_text(ls, e):
    costs = [-l["reward"][e].mean() for l in ls]
    return f"cost {np.mean(costs):.3f}" + (f" (seeds {min(costs):.3f} to {max(costs):.3f})" if len(ls) > 1 else "")


def save_episode(prefix, name, ls, e, floor, seeds=None):
    """The pair of figures for one episode e of one policy (ls = one log per training seed).
    prefix: <method>_<r15|r0>_step<NNNNN>; floor: the method's cumulative-reward axis limit;
    seeds: the training seed of each log (default 0, 1, ...), which sets its colour."""
    seeds = list(range(len(ls))) if seeds is None else list(seeds)
    assert len(seeds) == len(ls)
    SINGLE.mkdir(parents=True, exist_ok=True)
    head = f"{name}, episode {100000 + e} ({start_tag(e)}, {ls[0]['T'][e, 0]:.0f} K)"
    fig, axs = plt.subplots(4, 1, figsize=(8, 10.5), sharex=True)
    for ax, q in zip(axs, (*QUANTITIES, "reward")):
        draw(ax, q, ls, e, seeds)
        ax.set_ylabel(YLABEL.get(q, "cumulative reward\n(axis fixed per method)"))
    axs[3].set_ylim(floor, -0.03 * floor)
    axs[0].legend(frameon=False, fontsize=7, loc="best", ncol=2)
    axs[0].set_title(f"{head}\n{cost_text(ls, e)}", fontsize=10)
    axs[-1].set_xlabel("time (h)")
    fig.tight_layout()
    fig.savefig(SINGLE / f"{prefix}_{episode_name(e)}.png", dpi=110)
    plt.close(fig)

    fig, axs = plt.subplots(len(ls), 1, figsize=(8, 2.1 * len(ls) + 0.6), sharex=True, sharey=True)
    for s, ax, l in zip(seeds, np.atleast_1d(axs), ls):
        _setpoint(ax, l["setpoint"][e])
        ax.plot(HOURS, l["next_C_B"][e], color=SEED_COLOURS[s], lw=1.3, label="C_B")
        ax.set(ylim=YLIM["C_B"], ylabel="C_B (mol/L)")
        ax.set_title(f"training seed {s}: {cost_text([l], e)}", fontsize=9)
        _hour_lines(ax)
    np.atleast_1d(axs)[0].legend(frameon=False, fontsize=7, loc="best")
    np.atleast_1d(axs)[-1].set_xlabel("time (h)")
    fig.suptitle(head, x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(SINGLE / f"{prefix}_{episode_name(e)}_seeds.png", dpi=110)
    plt.close(fig)


def save_grid(filename, title, panels, e, quantity):
    """One quantity of episode e: a 2 x 2 grid of policies, panels = [(name, logs)]."""
    fig, axs = plt.subplots(2, 2, figsize=(12, 6.6), sharex=True, sharey=True)
    for ax, (name, ls) in zip(axs.flat, panels):
        draw(ax, quantity, ls, e)
        ax.set_title(f"{name}: {cost_text(ls, e)}", fontsize=9)
    for ax in axs[:, 0]:
        ax.set_ylabel(YLABEL[quantity])
    for ax in axs[1]:
        ax.set_xlabel("time (h)")
    axs[0, 0].legend(frameon=False, fontsize=7, loc="best")
    fig.suptitle(f"{title}, episode {100000 + e} ({start_tag(e)}, {panels[0][1][0]['T'][e, 0]:.0f} K)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    COMPARE.mkdir(parents=True, exist_ok=True)
    fig.savefig(COMPARE / filename, dpi=120)
    plt.close(fig)
