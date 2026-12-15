"""
Paper Figure 5: cumulative reward against time over an episode, for each method after 50,000 training
steps, both datasets, with the best PI controller. The reward squares the error, so large transients count far more than a small steady offset.

    python analysis/fig05_cumulative_reward_per_method.py

Columns: r15 | r0. Top row: all four methods. Bottom row: Diffusion-QL, CQL and the best PI only, on
their own scale. Averaging and the shared code: analysis/cumulative.py. At t = 6 h the cumulative
reward is -120 x the mean episode cost.

Writes analysis/figures/fig05_cumulative_reward_per_method.pdf/.png/_caption.txt, and the data:
_data.xlsx (sheets per_seed, summary, end_of_episode, references, references_end) with _data_notes.txt.
"""

import load
import cumulative

load.use_style()

fig, SHEETS, best_pi, end, pi_end = cumulative.figure("reward", "Cumulative reward (–)", y_sign=-1)
best_end = pi_end.loc[pi_end["best"], "cumulative"].iloc[0]

NOTES = f"""
Figure 5: data behind fig05_cumulative_reward_per_method.png
(made by analysis/fig05_cumulative_reward_per_method.py with analysis/cumulative.py).

SOURCES
  Methods:    MainTrajectoryLogs/<method>_<r15|r0>_seed<s>_ep<episode>_step50000_noise.csv
              (4 methods x 2 datasets x 5 training seeds x 20 episodes = 800 files of 120 steps)
  References: results/tracking_references/pi_<branch>_log.csv (Roy's 4 fixed-gain PIs, same 20 episodes)

CALCULATION
  step     reward = -((next_C_B - setpoint) / 0.1)^2  (dimensionless; the logged column)
  episode  running sum over its steps 0..k (cumulative reward at the end of step k, time_end_h = (k + 1) x 0.05 h)
  seed     mean of its 20 episodes' running sums at each step                 -> sheet per_seed
  line     mean of the 5 seed curves at each step; band = 95 % CI (t = 2.776, 4 dof) -> sheet summary
  Episodes are never pooled across seeds. The curve starts at 0 at t = 0. At t = 6 h it equals
  -120 x the seed's mean episode cost.
  Best PI: the PI with the lowest mean cost: {best_pi}. One controller, no training seeds:
  mean of its 20 episodes' running sums, no CI.

SHEET per_seed      method, dataset, train_seed, step, time_end_h, n_episodes (20), cumulative
SHEET summary       per method, dataset and step: n (5 seeds), mean, sd, se = sd / sqrt(n), t, ci95 = t x se,
                    ci_low, ci_high (the band)
SHEET end_of_episode  summary at the last step (t = 6 h): the episode return
SHEET references    the four PIs' cumulative curves (mean over 20 episodes); best = TRUE for the one drawn
SHEET references_end  the four PIs at t = 6 h
"""

ql = end[end["method"] == "ql"].set_index("dataset")["mean"]
neg = lambda v: f"{v:.1f}".replace("-", "−")      # true minus sign in the caption
CAPTION = rf"""
Figure 5. Cumulative reward, the running sum of −(($C_\mathrm{{B}}$ − $C_\mathrm{{B,sp}}$) / 0.1 mol/L)² over the
three-minute steps of an episode, for each method after 50,000 training steps on (a, c) the dataset with
15 % random episodes (r15) and (b, d) the PI-only dataset (r0). Each training seed's 20 evaluation episodes
are averaged first; lines and bands are the mean and 95 % confidence interval over the 5 seeds. Dashed
line: the best of the four fixed-gain PI controllers ({best_pi.replace('_', ' ')} branch) on the same
episodes. (a, b) All methods; (c, d) Diffusion-QL, CQL and the PI on a finer scale. The setpoint changes
at 2 h and 4 h (dotted lines). After 6 h: Diffusion-QL {neg(ql['r15'])} (r15) and {neg(ql['r0'])} (r0), best
PI {neg(best_end)}.
"""
load.save_figure(fig, __file__, SHEETS, CAPTION, NOTES)
print(end[["dataset", "method", "mean", "ci_low", "ci_high"]].round(3).to_string())
print(pi_end.round(3).to_string())


# ---- Two-column-paper version (Dillon, 9 Dec): r0 | r15 side by side in ONE column (3.5 in),
# log reward axis (0 at the top), thin seed lines + thick mean with a marker every hour, best PI in black.
# Fonts from Dillon's rcParams (8 pt Times). Writes figures/fig05_cumulative_reward_per_method_2col.pdf/.png.
import matplotlib.pyplot as plt                                     # noqa: E402
from matplotlib.lines import Line2D                                 # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, LogLocator  # noqa: E402
import numpy as np                                                  # noqa: E402

import style as S                                                   # noqa: E402

S.setup_paper()
per_seed2 = SHEETS["per_seed"]
summary2 = SHEETS["summary"]
best2 = SHEETS["references"][SHEETS["references"]["best"]]
EVERY_HOUR = (19, 20)                                               # steps 19, 39, ... end at t = 1, 2, ... h

fig2, axs = plt.subplots(1, 2, figsize=(load.COLUMN_WIDTH, 2.55), sharey=True, layout="constrained")
fig2.get_layout_engine().set(w_pad=0.02, h_pad=0.06, wspace=0.0)
for ax, d, title in zip(axs, ("r0", "r15"), ("(a) r0: PI data only", "(b) r15: PI + 15% random")):
    for m in ("bc", "nnbc", "cql", "ql"):                           # Diffusion-QL drawn last, on top
        c = S.METHODS[m][1]
        for _, sd in per_seed2[(per_seed2["method"] == m) & (per_seed2["dataset"] == d)].groupby("train_seed"):
            ax.plot(sd["time_end_h"], -sd["cumulative"], color=c, lw=0.35, alpha=0.5)
        sm = summary2[(summary2["method"] == m) & (summary2["dataset"] == d)]
        ax.plot(sm["time_end_h"], -sm["mean"], color=c, lw=1.1, marker=S.MARK[m], ms=3.0, mfc="white",
                mew=0.8, markevery=EVERY_HOUR, zorder=4)
    ax.plot(best2["time_end_h"], -best2["cumulative"], color="k", lw=1.1, marker="D", ms=3.0,
            markevery=EVERY_HOUR, zorder=5)
    ax.set_title(title, pad=3)
    ax.set_xlim(0, 6)
    ax.set_xticks(range(0, 7, 2))
    ax.set_xticks(range(0, 7), minor=True)
axs[1].set_xticklabels(["", "2", "4", "6"])                       # panels touch: one "0 | 6" label only
for a_ in axs:
    a_.set_xlabel("Time (h)", labelpad=0.5)               # close to the axis, room above the legend
ax = axs[0]
ax.set_yscale("log")
ax.set_ylim(1000, 1)                                                # inverted: 0 reward at the top
ax.yaxis.set_major_locator(FixedLocator([1, 10, 100, 1000]))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: rf"$-10^{{{np.log10(v):.0f}}}$"))
ax.yaxis.set_minor_locator(LogLocator(subs=np.arange(2, 10)))
ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_ylabel("Cumulative reward (–)")
handles2 = [Line2D([], [], color=S.METHODS[m][1], lw=1.1, marker=S.MARK[m], ms=3.0, mfc="white", mew=0.8,
                   label=S.METHODS[m][0]) for m in ("ql", "cql", "bc", "nnbc")]
handles2 += [Line2D([], [], color="0.4", lw=0.35, label="One training seed"),
             Line2D([], [], color="k", lw=1.1, marker="D", ms=3.0, label="PI controller")]
fig2.legend(handles=handles2, loc="outside lower center", ncol=3, frameon=False, mode="expand")
out2 = load.FIGURES / "fig05_cumulative_reward_per_method_2col"
fig2.savefig(f"{out2}.pdf")
fig2.savefig(f"{out2}.png", dpi=600)
print("saved", out2)
