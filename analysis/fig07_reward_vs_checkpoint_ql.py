"""
Paper Figure 7: mean reward per step of Diffusion-QL against training steps (the 10 saved checkpoints,
5,000-50,000), both datasets, normal sampler.

    python analysis/fig07_reward_vs_checkpoint_ql.py

Mean reward of an episode = mean over its 120 steps of -((C_B - setpoint) / 0.1)^2 (always <= 0).
At each checkpoint, each training seed's 20 evaluation episodes are averaged first; the line and
bars are the mean and 95 % CI (t, 4 dof) over the 5 seed means. Shown only: never used to pick a
checkpoint (every method is reported at 50,000 steps).
Axis: logarithmic in |reward| and inverted, so higher on the page is better.
Reference line: the best of Roy's four PI controllers on the same 20 episodes.

Writes analysis/figures/fig07_reward_vs_checkpoint_ql.pdf/.png/_caption.txt, and the data behind it:
_data.xlsx (sheets per_seed, summary, references) with _data_notes.txt explaining every column.
"""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
import numpy as np
import pandas as pd

import load

load.use_style()

# ---- data: one row per (dataset, training seed, checkpoint)
df = load.steps()
df = df[(df["method"] == "ql") & (df["sampler"] == "noise")]
episodes = load.episodes(df)                              # one row per episode (cost = -mean reward)
episodes["reward"] = -episodes["cost"]                    # mean reward per step of the episode
seeds = load.per_seed(episodes, measures=("reward",))     # one row per seed and checkpoint: mean of its episodes
seeds = seeds.merge(episodes.groupby(load.RUN_KEYS).size().rename("n_episodes").reset_index(), on=load.RUN_KEYS)
summary = load.ci_working(seeds, ["dataset", "checkpoint"], "reward")
LOG_CEILING = -1e-3                                       # |reward| on a log axis cannot reach 0: CI high clipped here
summary["ci_high_drawn"] = summary["ci_high"].clip(upper=LOG_CEILING)

# best PI reference (same 20 episodes)
PI_FILES = {b: load.ROOT / "results" / "tracking_references" / f"pi_{b}_log.csv"
            for b in ("cold_low", "cold_high", "hot_low", "hot_high")}
pi_logs = {b: pd.read_csv(f) for b, f in PI_FILES.items()}
pi = {b: log["reward"].mean() for b, log in pi_logs.items()}
best_pi_branch = max(pi, key=pi.get)
best_pi = pi[best_pi_branch]

# ---- figure: |reward| on an inverted log axis, labelled with the reward itself
fig, ax = plt.subplots(figsize=(load.COLUMN_WIDTH, 2.5), layout="constrained")
marker = {"r15": "o", "r0": "s"}
nudge = {"r15": -500, "r0": 500}                          # x offset (steps) so the two sets of bars do not overlap
for d in ("r15", "r0"):
    c = load.DATASET_COLOURS[d]
    s = summary[summary["dataset"] == d].sort_values("checkpoint")
    x, mag = s["checkpoint"] + nudge[d], -s["mean"]
    ax.errorbar(x, mag, yerr=[mag - (-s["ci_high_drawn"]), (-s["ci_low"]) - mag], fmt=marker[d] + "-",
                color=c, ms=3.4, mec="white", mew=0.4, lw=1.0, elinewidth=0.8, capsize=1.8, capthick=0.7, zorder=3)

ax.axhline(-best_pi, color=load.GREY, lw=0.7, ls=(0, (4, 2.5)), zorder=2)
ax.text(6_000, -best_pi * 0.93, f"best PI ({best_pi_branch.replace('_', ' ')})", color=load.GREY,
        fontsize=load.FS_NOTE, ha="left", va="bottom")

ax.set_yscale("log")
ax.yaxis.set_major_locator(FixedLocator([0.02, 0.05, 0.1, 0.2, 0.5, 1]))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"−{v:g}"))     # label |reward| as the reward
ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_ylim(1.5, 0.02)                                    # inverted: best (closest to 0) at the top; holds every CI
ax.set_xlim(2_500, 52_500)
ax.set_xticks([10_000, 20_000, 30_000, 40_000, 50_000], ["10k", "20k", "30k", "40k", "50k"])
ax.set_xlabel("Training steps")
ax.set_ylabel("Mean reward per step (–)")
handles = [Line2D([], [], color=load.DATASET_COLOURS[d], marker=marker[d], ms=3.4, mec="white", mew=0.4,
                  label=load.DATASET_NAMES[d]) for d in ("r15", "r0")]
ax.legend(handles=handles, loc="lower right",
          handletextpad=0.4, borderaxespad=0.2, labelspacing=0.3)

# ---- the data behind the figure (one sheet per level), in the plotted order
order = {"r15": 0, "r0": 1}
per_seed_sheet = (seeds[["dataset", "checkpoint", "train_seed", "method", "sampler", "n_episodes", "reward"]]
                  .sort_values(["dataset", "checkpoint", "train_seed"], key=lambda c: c.map(order) if c.name == "dataset" else c)
                  .reset_index(drop=True))
summary_sheet = summary.sort_values(["dataset", "checkpoint"], key=lambda c: c.map(order) if c.name == "dataset" else c
                                    ).reset_index(drop=True)
references_sheet = pd.DataFrame([{
    "controller": f"PI {b}", "branch": b, "n_episodes": log["seed"].nunique(), "n_steps": len(log),
    "reward": pi[b], "best": b == best_pi_branch, "drawn": b == best_pi_branch,
    "source": PI_FILES[b].relative_to(load.ROOT).as_posix()} for b, log in pi_logs.items()])
SHEETS = {"per_seed": per_seed_sheet, "summary": summary_sheet, "references": references_sheet}

NOTES = f"""
Figure 7: data behind fig07_reward_vs_checkpoint_ql.png (made by analysis/fig07_reward_vs_checkpoint_ql.py).
Diffusion-QL only.

SOURCES
  Diffusion-QL: MainTrajectoryLogs/ql_<r15|r0>_seed<s>_ep<episode>_step<N>_noise.csv, N = 5,000-50,000
                (2 datasets x 5 training seeds x 10 checkpoints x 20 episodes = 2,000 files of 120 steps)
  Reference:    results/tracking_references/pi_<branch>_log.csv (20 episodes x 120 steps each)
FILTERS
  method = ql (Diffusion-QL); sampler = noise (normal evaluation); every saved checkpoint.

HOW EACH LEVEL IS COMPUTED FROM THE ONE BELOW
  step     reward = -((next_C_B - setpoint) / 0.1)^2           (logged by the environment; <= 0)
  episode  reward = mean over the episode's 120 steps of reward (not saved here: 2,000 rows)
  seed     reward = mean of that seed's 20 episode rewards, per checkpoint   -> sheet per_seed
  summary  mean and 95 % CI over the 5 seed rewards, per checkpoint          -> sheet summary
  The 5 seed means are the samples for the CI; episodes are never pooled across seeds.

HOW IT IS DRAWN
  Line and markers: summary mean. Bars: ci_low to ci_high_drawn. r15 is drawn 500 steps left and r0
  500 steps right of the checkpoint so the bars do not overlap. Individual seeds are not drawn
  (10 lines would hide the means); they are in sheet per_seed. The y axis is logarithmic in |reward|
  and inverted, labelled with the reward itself, so a point higher on the page is better.

SHEET per_seed  (one row per dataset x checkpoint x training seed)
  dataset      r15 = 4 PI + 15 % random APRBS episodes; r0 = 4 PI only
  checkpoint   training steps of the networks evaluated (5,000-50,000)
  train_seed   training seed 0-4
  method       ql (Diffusion-QL); sampler = noise (normal evaluation)
  n_episodes   evaluation episodes averaged (20; env seeds 100,000-100,019)
  reward       mean reward per step of this seed at this checkpoint (higher, i.e. closer to 0, is better)

SHEET summary  (one row per dataset x checkpoint: the line and bars)
  n             number of seeds (5)
  mean          mean of the 5 seed rewards                       (line)
  sd            sample standard deviation of the 5 seed rewards (n - 1)
  se            standard error = sd / sqrt(n)
  t             Student t, 95 %, n - 1 = 4 degrees of freedom = {load.T_CRITICAL}
  ci95          CI half-width = t * se
  ci_low        mean - ci95;  ci_high = mean + ci95              (bar ends)
  ci_high_drawn ci_high as drawn: clipped at {LOG_CEILING:g} because |reward| on a log axis cannot
                reach 0 (equal to ci_high unless ci_high >= {LOG_CEILING:g})

SHEET references  (Roy's four fixed-gain PI controllers on the same 20 episodes)
  reward        mean over all 2,400 steps of reward
  best, drawn   TRUE for the highest-reward PI, drawn as the dashed "best PI" line
  source        the log file read
"""

CAPTION = rf"""
Figure 7. Mean reward per step of Diffusion-QL against training steps, evaluated at each of the 10 saved
checkpoints, for policies trained on the dataset with 15 % random episodes (r15, circles) and on the
PI-only dataset (r0, squares). Reward is −(($C_\mathrm{{B}}$ − $C_\mathrm{{B,sp}}$) / 0.1 mol/L)², averaged
over the 120 three-minute steps of an episode (higher, i.e. closer to zero, is better). Lines: mean over
the 5 training seeds, each seed first averaged over the same 20 evaluation episodes; bars: 95 %
confidence interval over the seeds (the two datasets are drawn slightly apart for legibility). Dashed line: the best of the four fixed-gain PI controllers
({best_pi_branch.replace('_', ' ')} branch, reward {f"{best_pi:.3g}".replace("-", "−")}) on the same
episodes. Logarithmic axis in |reward|, inverted so that better rewards are higher.
"""
load.save_figure(fig, __file__, SHEETS, CAPTION, NOTES)

import style as S                                                   # noqa: E402

# ---- Two-column-paper version (Dillon, 10 Dec): One panel, one column wide
# (3.5 in), style.setup_paper; both datasets overlaid as mean line + shaded 95 % CI band at the true checkpoints
# (no nudge); r0 orange squares (dashed), r15 blue circles (solid); best PI black dashed; legend below, no frame.
# Writes figures/fig07_reward_vs_checkpoint_ql_2col.pdf/.png.
from matplotlib.patches import Patch                                # noqa: E402

S.setup_paper()
fig2, ax = plt.subplots(figsize=(load.COLUMN_WIDTH, S.PAIR_HEIGHT), layout="constrained")
fig2.get_layout_engine().set(w_pad=0.02, h_pad=0.06)
PAPER = {"r0": dict(c=S.ORANGE, marker="s", ls=(0, (3, 1.6)), label="r0: PI only"),
         "r15": dict(c=S.BLUE, marker="o", ls="-", label="r15: PI + 15% random")}
for d, st in PAPER.items():
    sm = summary[summary["dataset"] == d].sort_values("checkpoint")
    ax.fill_between(sm["checkpoint"], -sm["ci_high_drawn"], -sm["ci_low"], color=st["c"], alpha=0.18, lw=0, zorder=1)
    ax.plot(sm["checkpoint"], -sm["mean"], color=st["c"], marker=st["marker"], ls=st["ls"], ms=3.0, mfc=st["c"],
            mec=st["c"], lw=1.0, zorder=3)
ax.axhline(-best_pi, color="k", lw=0.9, ls=(0, (4, 2)), zorder=2)
ax.set_xlim(2_500, 52_500)
ax.set_xticks([10_000, 20_000, 30_000, 40_000, 50_000], ["10k", "20k", "30k", "40k", "50k"])
ax.set_xlabel("Training steps", labelpad=0.5)
ax.set_yscale("log")
ax.yaxis.set_major_locator(FixedLocator([0.02, 0.05, 0.1, 0.2, 0.5, 1]))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"−{v:g}"))
ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_ylim(1.5, 0.02)                                              # inverted: best (closest to 0) at the top
ax.set_ylabel("Mean reward per step (–)")
handles2 = [Line2D([], [], color=st["c"], marker=st["marker"], ls=st["ls"], ms=3.0, lw=1.0, label=st["label"])
            for st in PAPER.values()]
handles2 += [Patch(fc="0.5", alpha=0.3, lw=0, label="95% CI"),
             Line2D([], [], color="k", lw=0.9, ls=(0, (4, 2)), label="Best PI")]
fig2.legend(handles=handles2, loc="outside lower center", ncol=4, frameon=False, handlelength=1.6, columnspacing=0.8)  # one row: 3.43 of 3.5 in
out2 = load.FIGURES / "fig07_reward_vs_checkpoint_ql_2col"
fig2.savefig(f"{out2}.pdf")
fig2.savefig(f"{out2}.png", dpi=600)
print("saved", out2)
