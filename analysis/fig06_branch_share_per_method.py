"""
Paper Figure 6: share of evaluation steps each method spends on each operating branch, after 50,000 training
steps, r0 | r15 side by side in one column of the two-column paper (Dillon, 10 Dec). Horizontal stacked
bars, so the method names are written once, at full length, on the left; numbers inside segments of at
least 8 %.

    python analysis/fig06_branch_share_per_method.py

Data: the step logs (load.steps()). What is counted: the action applied at every step, normal sampler, 20 evaluation episodes x 5 training
seeds x 120 steps = 12,000 steps per method and dataset, start-up included; the branch of an action is its
band in load.ACTION_BANDS; "near a peak" = the two narrow gaps at the C_B peaks between the bands.
Pooled over seeds: a share of steps, not a per-seed statistic, so no CI.

Writes analysis/figures/fig06_branch_share_per_method.pdf/.png.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

import load
import style as S

METHODS = ("ql", "cql", "bc", "nnbc")                     # top to bottom
CHECKPOINT = 50_000

# ---- shares of steps in each band
df = load.steps()
run = df[(df["checkpoint"] == CHECKPOINT) & (df["sampler"] == "noise") & df["method"].isin(METHODS)]
assert len(run) == len(METHODS) * 2 * 5 * 20 * 120


def band_of(a):
    """Band of each action ('peak' in the two gaps between bands)."""
    out = np.full(len(a), "peak", dtype=object)
    for name, (lo, hi) in load.ACTION_BANDS.items():
        out[(a >= lo) & (a <= hi)] = name
    return out


share_rows = []
for m in METHODS:
    for d in ("r0", "r15"):
        a = run.loc[(run["method"] == m) & (run["dataset"] == d), "action"].to_numpy()
        b = pd.Series(band_of(a)).value_counts(normalize=True) * 100
        share_rows.append({"method": m, "dataset": d, "n_steps": len(a),
                           **{f"{k}_pct": b.get(k, 0.0) for k in (*load.ACTION_BANDS, "peak")}})
shares = pd.DataFrame(share_rows).set_index(["dataset", "method"])
NAMES = {"ql": "Diffusion-QL", "cql": "CQL", "bc": "Diffusion BC", "nnbc": "NN BC"}
SEGMENTS = [(k, *S.REGIONS[k]) for k in ("cold_low", "cold_high", "valley", "hot_low", "hot_high")]
SEGMENTS.append(("peak", "Near a peak", "white"))
DARK = {"cold_low", "hot_high"}                           # white numbers on these
MIN_LABEL = 8.0                                           # % : smaller segments are left unlabelled

row_sums = shares[[f"{k}_pct" for k, *_ in SEGMENTS]].sum(axis=1)
assert np.allclose(row_sums, 100, atol=0.01), row_sums

S.setup_paper()
fig, axs = plt.subplots(1, 2, figsize=(load.COLUMN_WIDTH, 2.1), sharey=True, layout="constrained")
fig.get_layout_engine().set(w_pad=0.02, h_pad=0.04, wspace=0.0)
y = np.arange(len(METHODS))
for ax, d, title in zip(axs, ("r0", "r15"), ("(a) r0: PI data only", "(b) r15: PI + 15% random")):
    left = np.zeros(len(METHODS))
    for k, _, colour in SEGMENTS:
        w = np.array([shares.loc[(d, m), f"{k}_pct"] for m in METHODS])
        ax.barh(y, w, left=left, height=0.7, color=colour, ec="k", lw=0.4, zorder=2)
        for yi, (l, wi) in enumerate(zip(left, w)):
            if wi >= MIN_LABEL:
                ax.text(l + wi / 2, yi, f"{wi:.0f}", ha="center", va="center", zorder=3,
                        color="white" if k in DARK else "k")
        left += w
    ax.set_title(title, pad=3)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100])
    ax.set_xticks([25, 75], minor=True)
    ax.set_xlabel("Share of steps (%)", labelpad=0.5)
    ax.grid(axis="y", visible=False)
axs[1].set_xticklabels(["", "50", "100"])                 # panels touch: one "100 | 0" label only
axs[0].set_yticks(y, [NAMES[m] for m in METHODS])
axs[0].set_ylim(len(METHODS) - 0.5, -0.5)                 # first method at the top
axs[0].tick_params(axis="y", which="both", length=0)

handles = [Patch(fc=c, ec="k", lw=0.4, label=n) for _, n, c in SEGMENTS]
# legend: matplotlib fills column by column, so with 4 columns this order gives row 1 = cold low, cold high,
# hot low, hot high and row 2 = valley, near a peak (Dillon, 10 Dec)
by_key = dict(zip([k for k, *_ in SEGMENTS], handles))
handles = [by_key[k] for k in ("cold_low", "valley", "cold_high", "peak", "hot_low", "hot_high")]
fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False, handlelength=1.4,
           columnspacing=1.0)
out = load.FIGURES / "fig06_branch_share_per_method"
fig.savefig(f"{out}.pdf")
fig.savefig(f"{out}.png", dpi=600)
print("saved", out)
print(shares.round(1).to_string())
