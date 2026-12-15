"""
Paper Figure 9: total variation of the input (dilution rate D) of each method on both datasets at 50,000 training
steps (Dillon, 10 Dec; restyled 11 Dec after Dillon's mean-reward dot plot: (a) r0 above (b) r15, one colour
per method, PI as its own column).

    python analysis/fig09_input_tv_per_method.py

TV = sum over the episode of |D(t+1) - D(t)| (1/h): how much the dilution rate is moved; lower = smoother,
less actuator wear. Definitions, averaging and references: analysis/metrics.py.

The random policy (1,852 1/h) is off scale.
Drawn as a dot plot after Dillon's mean-reward figure (11 Dec; metrics.dot_figure): (a) r0 above (b) r15;
per method the 5 training seeds (each the mean of its 20 episodes; filled circles in the method colour) left,
the mean and 95 % CI over the seeds (square, black bar) right; the best PI (hot high) as its own column
(black diamond) with a dotted line.
Second column: the same Diffusion-QL networks sampled without the denoising noise (no-noise ablation,
evaluation only; Diffusion-QL blue, white-faced markers), to show how much of the input movement comes from
the sampling noise.
Writes analysis/figures/fig09_input_tv_per_method.pdf/.png and _data.xlsx.
"""
import metrics

ep, seeds, summary, refs, (r_high, r_low, best) = metrics.tables(nonoise=True)
METHODS = ("ql", "ql_nonoise", "cql", "bc", "nnbc")
pi = float(refs.loc[refs["controller"] == best, "tv_input"].iloc[0])
shown = seeds["method"].isin(METHODS)
top = float(max(seeds.loc[shown, "tv_input"].max(),
                summary.loc[(summary["measure"] == "tv_input") & summary["method"].isin(METHODS), "ci_high"].max()))
# Same size and theme as Dillon's mean-reward dot plot (REWARD.png, 11 Dec): style.py target report_column,
# 2.88 x 3.50 in, 8 / 9 pt. Six columns at 2.88 in leave about 34 pt per name, so (Dillon, 11 Dec: names must not
# crowd) the two Diffusion-QL columns are "DQL with noise" / "DQL no noise" (Dillon's wording), and NN BC is on
# two lines; "with noise" is too wide for one line, so each DQL name takes three. Gaps between neighbouring names are checked below.
TICKS = {"ql": "DQL\nwith\nnoise", "ql_nonoise": "DQL\nno\nnoise", "nnbc": "NN\nBC"}
MIN_GAP_PT = 5                                             # about 2.5 spaces at 8 pt
fig = metrics.dot_figure("tv_input", seeds, summary, pi, methods=METHODS, lim=(0, 10 * (top // 10 + 1)),
                         width=2.88, height=3.50, target="report_column", ticks=TICKS)
ax = fig.axes[1]                                           # the bottom panel carries the method names
fig.canvas.draw()
r = fig.canvas.get_renderer()
boxes = [t.get_window_extent(r) for t in ax.get_xticklabels() if t.get_text()]
gaps = [(b1.x0 - b0.x1) * 72 / fig.dpi for b0, b1 in zip(boxes, boxes[1:])]
print("gaps between method names (pt):", [round(g, 1) for g in gaps])
assert min(gaps) >= MIN_GAP_PT, f"method names closer than {MIN_GAP_PT} pt"
metrics.save(fig, __file__, seeds[shown], summary[summary["method"].isin(METHODS)], refs, "tv_input")
