"""
Paper Figure 8: C_B against time in episode 100000 for Diffusion-QL with its
normal sampler, Diffusion-QL without the denoising noise, and CQL, after 50,000 training steps: all 5
training seeds overlaid in each panel. Rows: the three policies; columns: r15 and r0.

    python analysis/fig08_episode_seeds_overlaid_ql_cql.py

Shared code: analysis/episode_compare.py. Each seed has the same colour in every panel.

Writes analysis/figures/fig08_episode_seeds_overlaid_ql_cql.pdf/.png/_caption.txt, and the data:
_data.xlsx (sheets steps, per_run, reward_label) with _data_notes.txt explaining every column.

The paper figure (Diffusion-QL only, normal sampler | no noise) is written last, in two sizes:
fig08_episode_seeds_overlaid_ql_1col.pdf/.png (one column) and fig08_episode_seeds_overlaid_ql_fullwidth.pdf/.png.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

import load
import episode_compare as ec

load.use_style()

run = ec.runs()
lo, hi = ec.y_range(run)
start_T = run.loc[run["step"] == 0, "T"].iloc[0]
c_b0 = run.loc[run["step"] == 0, "C_B"].iloc[0]
SHEETS = ec.sheets(run)

# mean reward of the episode: per seed (sheet per_run), then mean and 95 % CI over the 5 seeds
reward_ci = load.ci_working(SHEETS["per_run"], ["policy", "dataset"], "mean_reward").set_index(["policy", "dataset"])

# 1 column wide, at most 2 panels per row (load.py): rows = policies, columns = datasets
fig, axes = plt.subplots(3, 2, figsize=(ec.TEXT_WIDTH, 5.6), sharex=True, sharey=True, layout="constrained")
for row, pol in enumerate(ec.POLICIES):
    for col, d in enumerate(ec.DATASETS):
        ax = axes[row, col]
        p = run[(run["dataset"] == d) & (run["policy"] == pol)]
        ec.draw_setpoint(ax, p[p["train_seed"] == 0].sort_values("step"))
        for s in range(5):
            ec.draw_c_b(ax, p[p["train_seed"] == s].sort_values("step"), ec.SEED_COLOURS[s], lw=0.8)
        r = reward_ci.loc[(pol, d)]
        ax.text(0.98, 0.97, f"{r['mean']:.3f} ± {r['ci95']:.3f}".replace("-", "−"),
                transform=ax.transAxes, fontsize=load.FS_NOTE, ha="right", va="top")
        letter = "abcdef"[2 * row + col]
        ax.text(0, 1.03, rf"$\mathbf{{({letter})}}$  {ec.SHORT[pol]}, {d}", transform=ax.transAxes,
                fontsize=load.FS_TITLE, ha="left", va="bottom")
    axes[row, 0].set_ylabel(r"$C_\mathrm{B}$ (mol/L)")
axes[0, 0].set_ylim(lo, hi)
axes[0, 0].yaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]))
axes[0, 0].set_xlim(0, 6)
axes[0, 0].set_xticks([0, 2, 4, 6])
for ax in axes[-1]:
    ax.set_xlabel("Time (h)")
handles = [Line2D([], [], color=ec.SEED_COLOURS[s], lw=0.9, label=f"Seed {s}") for s in range(5)]
handles.append(Line2D([], [], label="Setpoint", **ec.SETPOINT_STYLE))
fig.legend(handles=handles, loc="outside upper center", ncol=3, handlelength=1.8, columnspacing=1.0)

SHEETS["reward_label"] = reward_ci.reset_index()
NOTES = f"""
Figure 8: data behind fig08_episode_seeds_overlaid_ql_cql.png
(made by analysis/fig08_episode_seeds_overlaid_ql_cql.py with analysis/episode_compare.py).

WHAT IS SHOWN
  Episode {ec.EPISODE} (hot start at {start_T:.1f} K), checkpoint {ec.CHECKPOINT:,}. Rows: Diffusion-QL normal sampler
  ("Normal"), Diffusion-QL no denoising noise ("No noise"), CQL; columns r15 (4 PI + 15 % random APRBS episodes)
  and r0 (4 PI only). In each panel the 5 training seeds are overlaid, one colour per seed (the same in every
  panel). y range {lo:.2f}-{hi:.2f} mol/L; initial C_B {c_b0:.3f} mol/L.
  Number in each panel: mean reward per step of this episode, mean over the 5 seeds +- 95 % CI half-width
  (t = 2.776, 4 dof)  -> sheet reward_label.
{ec.NOTES_COMMON}
SHEET reward_label  per policy and dataset: n (5 seeds), mean, sd, se, t, ci95, ci_low, ci_high of mean_reward
                    (the per-seed values are in sheet per_run); the number shows mean +- ci95
"""

CAPTION = rf"""
Figure 8. $C_\mathrm{{B}}$ in episode 100000 (a hot start at {start_T:.0f} K) under Diffusion-QL with its normal sampler
(a, b; "Normal"), the same Diffusion-QL networks sampled without the denoising noise (c, d; "No noise") and CQL
(e, f), each after 50,000 training steps on the dataset with 15 % random episodes (r15; a, c, e) or the PI-only
dataset (r0; b, d, f). Each coloured line is one of the 5 training seeds (the same colour in every panel); dashed
line: the setpoint, which changes at 2 h and 4 h. All panels share the same axes, scaled to the period after the
first {ec.START_UP_H * 60:.0f} min; the start-up from $C_\mathrm{{B}}$ = {c_b0:.2f} mol/L runs off the scale. Number in each panel: mean
reward per step, mean and 95 % confidence interval over the 5 seeds.
"""
load.save_figure(fig, __file__, SHEETS, CAPTION, NOTES)
print(SHEETS["per_run"].round(4).to_string())

# ---- shared by the paper versions: one colour per training seed (the same in every panel, Dillon, 8 Dec) and
# the y range, fitted to the Diffusion-QL runs from 0.5 h on (the start-up runs off the scale).
import style as S                                                   # noqa: E402

SEED_COLOURS_SPEC = ("k", S.ORANGE, S.GREEN, S.PURPLE, S.CYAN)          # seeds 0-4
ql_run = run[run["policy"].isin(("ql_noise", "ql_nonoise"))]
late = ql_run.loc[ql_run["time_end_h"] > ec.START_UP_H, "next_C_B"]
y_lo = np.floor(min(late.min(), ql_run["setpoint"].min()) * 50 - 0.5) / 50      # round outward to 0.02 mol/L
y_hi = np.ceil(max(late.max(), ql_run["setpoint"].max()) * 50 + 0.5) / 50
assert late.between(y_lo, y_hi).all()                                             # nothing cut off after the start-up

# ---- Two-column-paper versions (Dillon, 10 Dec): Diffusion-QL only, CQL removed; theme style.setup_paper.
# 2 x 2: rows r0, r15 (as Figs 05 and 11); left column normal sampler, right column no denoising noise.
# Seed colours and y range as defined above. Two sizes: one column (3.5 in) and full page
# width (ec.PAGE_WIDTH, 7.2 in). Writes figures/fig08_episode_seeds_overlaid_ql_{1col,fullwidth}.pdf/.png.
from matplotlib.ticker import MultipleLocator                       # noqa: E402

PAPER_POL = {"ql_noise": "normal sampler", "ql_nonoise": "no noise"}


def paper_version(width, height, name):
    S.setup_paper()
    fig, axes = plt.subplots(2, 2, figsize=(width, height), sharex=True, sharey=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.03, hspace=0.04)
    for row, d in enumerate(("r0", "r15")):
        for col, pol in enumerate(PAPER_POL):
            ax = axes[row, col]
            p = run[(run["dataset"] == d) & (run["policy"] == pol)]
            for s in range(5):
                ep = p[p["train_seed"] == s].sort_values("step")
                ax.plot(np.r_[0.0, ep["time_end_h"]], np.r_[ep["C_B"].iloc[0], ep["next_C_B"]],
                        color=SEED_COLOURS_SPEC[s], lw=0.7, zorder=3)
            sp = p[p["train_seed"] == 0].sort_values("step")
            ax.stairs(sp["setpoint"].to_numpy(), np.r_[sp["time_h"], 6.0], color=S.RED, ls="--", lw=0.9,
                      baseline=None, zorder=5)
            r = reward_ci.loc[(pol, d)]
            ax.text(0.97, 0.95, f"{r['mean']:.3f} ± {r['ci95']:.3f}".replace("-", "−"), transform=ax.transAxes,
                    ha="right", va="top", bbox=dict(fc="white", ec="none", pad=0.8), zorder=6)
            ax.set_title(f"({'abcd'[2 * row + col]}) {d}: {PAPER_POL[pol]}", pad=3)
        axes[row, 0].set_ylabel(r"$C_\mathrm{B}$ (mol L$^{-1}$)")
    ax = axes[0, 0]
    ax.set(xlim=(0, 6), ylim=(y_lo, y_hi))
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ax.xaxis.set_minor_locator(MultipleLocator(1))
    ax.set_yticks(np.arange(np.ceil(y_lo * 20) / 20, y_hi + 1e-9, 0.05))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.2f}")
    for a in axes[-1]:
        a.set_xlabel("Time (h)", labelpad=0.5)
    handles = [Line2D([], [], color=c, lw=1.0, label=f"Seed {s}") for s, c in enumerate(SEED_COLOURS_SPEC)]
    handles.append(Line2D([], [], color=S.RED, ls="--", lw=0.9, label="Setpoint"))
    fig.legend(handles=handles, loc="outside lower center", ncol=6 if width > 5 else 3, frameon=False,
               handlelength=1.8, columnspacing=1.0)
    out = load.FIGURES / name
    fig.savefig(f"{out}.pdf")
    fig.savefig(f"{out}.png", dpi=600)
    plt.close(fig)
    print("saved", out)


paper_version(load.COLUMN_WIDTH, 3.6, "fig08_episode_seeds_overlaid_ql_1col")
paper_version(ec.PAGE_WIDTH, 4.0, "fig08_episode_seeds_overlaid_ql_fullwidth")
