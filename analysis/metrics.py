"""
Shared code for paper Figure 9 (Dillon, 10 Dec): extra performance measures, per episode, then
per training seed, at the final checkpoint (50,000 steps), normal sampler. Not an entry point.

Measures (e = next_C_B - setpoint in mol/L, the same error the reward uses; dt = 0.05 h; u = D in 1/h):
    reward        mean reward per step of the episode 
    score         normalised score, 100 x (R - R_low) / (R_high - R_low) (the D4RL convention). R = the
                  episode's mean reward per step (the return / 120: the factor cancels in the ratio);
                  R_high = the best PI controller, R_low = the uniform random policy
                  (results/tracking_references/random_log.csv, made by 04_summarise_tracking.py), each the mean
                  over the same 20 evaluation episodes. 0 = random, 100 = best PI; above 100 beats the PI.
    iae           integral absolute error, sum |e| dt (mol h/L); the same as load.tracking_measures' iae
    ise           integral squared error, sum e^2 dt (mol^2 h/L^2). With reward = -(e / 0.1)^2 over 120 steps,
                  ise = -0.06 x reward exactly (checked below): it carries the same information as the reward
    tv_input      total variation of the input, sum_t |D_(t+1) - D_t| over the 119 step-to-step changes of
                  the applied dilution rate (1/h)
    success       1 if the episode holds all 3 setpoints (load.py's "held" = 1: |C_B / setpoint - 1| <= 2 %
                  over the whole last 30 min of each setpoint), else 0. Per seed: the share of its 20
                  episodes that succeed; reported in %.
Per seed: the mean of its 20 episodes; then mean and 95 % CI (t, 4 dof) over the 5 seeds.
References (one controller each, no training seeds, so no CI): the four PI controllers, the best constant
action and the random policy, on the same 20 episodes.
"""

import numpy as np
import pandas as pd

import load

CHECKPOINT = 50_000
MEASURES = ("reward", "score", "iae", "ise", "tv_input", "success")
LABELS = {"reward": "Mean reward per step (–)", "score": "Normalised score (–)",
          "iae": "IAE (mol h L$^{-1}$)", "ise": "ISE (mol$^2$ h L$^{-2}$)",
          "tv_input": "Total input variation (h$^{-1}$)", "success": "Success rate (%)"}
REF_DIR = load.ROOT / "results" / "tracking_references"
REFERENCES = {f"PI {b.replace('_', ' ')}": f"pi_{b}" for b in ("cold_low", "cold_high", "hot_low", "hot_high")}
REFERENCES.update({"best constant (+0.66)": "constant_+0.66", "random": "random"})


def per_episode(df):
    """One row per episode (keys + 'episode') with every measure except score (it needs the anchors)."""
    keys = [k for k in (*load.RUN_KEYS, "episode") if k in df.columns]
    d = df.sort_values(keys + ["step"]).copy()
    d["e"] = d["next_C_B"] - d["setpoint"]
    g = d.groupby(keys)
    out = pd.DataFrame({
        "reward": g["reward"].mean(),
        "iae": g["e"].apply(lambda e: e.abs().sum() * load.STEP_H),
        "ise": g["e"].apply(lambda e: (e ** 2).sum() * load.STEP_H),
        "tv_input": g["D"].apply(lambda u: u.diff().abs().sum()),
        "n_steps": g.size(),
    })
    # success: all 3 setpoints held (load.py's held definition: last HELD_STEPS of each setpoint)
    last = d[(d["step"] % load.STEPS_PER_SETPOINT) >= load.STEPS_PER_SETPOINT - load.HELD_STEPS]
    seg_ok = (last.assign(rel=(last["next_C_B"] / last["setpoint"] - 1).abs(),
                          segment=last["step"] // load.STEPS_PER_SETPOINT)
              .groupby(keys + ["segment"])["rel"].max() <= load.HELD_BAND)
    out["success"] = seg_ok.groupby(keys).all().astype(float) * 100
    assert (out["n_steps"] == 120).all()
    assert np.allclose(out["ise"], -0.06 * out["reward"], rtol=1e-6), "ISE should be -0.06 x mean reward"
    return out.drop(columns="n_steps").reset_index()


def references():
    """One row per reference controller: every measure, mean over its 20 episodes."""
    rows = []
    for name, stem in REFERENCES.items():
        log = pd.read_csv(REF_DIR / f"{stem}_log.csv").rename(columns={"seed": "episode"})
        assert log["episode"].nunique() == 20 and len(log) == 2400, stem
        ep = per_episode(log)
        rows.append({"controller": name, **ep[[m for m in MEASURES if m != "score"]].mean().to_dict(),
                     "source": f"results/tracking_references/{stem}_log.csv"})
    return pd.DataFrame(rows)


def anchors(refs):
    """R_high (best PI) and R_low (random), mean reward per step."""
    pis = refs[refs["controller"].str.startswith("PI ")]
    best = pis.loc[pis["reward"].idxmax()]
    return float(best["reward"]), float(refs.loc[refs["controller"] == "random", "reward"].iloc[0]), best["controller"]


def score(reward, r_high, r_low):
    return 100 * (reward - r_low) / (r_high - r_low)


def tables(nonoise=False):
    """per_episode, per_seed, summary (mean and CI per dataset x method x measure), refs, (R_high, R_low, best)."""
    df = load.steps()
    keep = (df["sampler"] == "noise") | (nonoise & (df["method"] == "ql") & (df["sampler"] == "nonoise"))
    df = df[(df["checkpoint"] == CHECKPOINT) & keep].copy()
    # no-noise ablation (Diffusion-QL only, same networks, evaluation only) as its own "method" ql_nonoise
    df.loc[df["sampler"] == "nonoise", "method"] = "ql_nonoise"
    ep = per_episode(df)
    refs = references()
    r_high, r_low, best = anchors(refs)
    ep["score"] = score(ep["reward"], r_high, r_low)
    refs["score"] = score(refs["reward"], r_high, r_low)
    seeds = ep.groupby(load.RUN_KEYS)[list(MEASURES)].mean().reset_index()
    seeds = seeds.merge(ep.groupby(load.RUN_KEYS).size().rename("n_episodes").reset_index(), on=load.RUN_KEYS)
    assert (seeds["n_episodes"] == 20).all()
    summary = pd.concat([load.ci_working(seeds, ["dataset", "method"], m).assign(measure=m) for m in MEASURES],
                        ignore_index=True)
    return ep, seeds, summary, refs, (r_high, r_low, best)


def save(fig, script, seeds, summary, refs, measure):
    """PDF + PNG at 600 dpi, and the numbers plotted (per_seed, summary, references) as .xlsx."""
    from pathlib import Path
    name = Path(script).stem
    out = load.FIGURES / name
    fig.savefig(f"{out}.pdf")
    fig.savefig(f"{out}.png", dpi=600)
    load._write_workbook(load.FIGURES / f"{name}_data.xlsx", {
        "per_seed": seeds[load.RUN_KEYS + ["n_episodes", measure]],
        "summary": summary[summary["measure"] == measure].drop(columns="measure"),
        "references": refs[["controller", measure, "source"]]})
    print("saved", out)


# ---- dot plot after Dillon's mean-reward figure (11 Dec): per method, the 5
# training seeds (filled circles, method colour, black edge) left and the mean and 95 % CI over the seeds
# (square, black bar) right; the best PI as its own column (black diamond) with a dotted line. One dataset per
# panel. Diffusion-QL without the denoising noise: Diffusion-QL blue, white-faced markers (same networks).
DOT_TICKS = {"ql": "Diffusion-\nQL", "ql_nonoise": "Diffusion-\nQL\nno noise", "cql": "CQL", "bc": "Diffusion\nBC",
             "nnbc": "NN BC", "pi": "PI"}
DOT_NAMES = {"ql": "Diffusion-QL", "ql_nonoise": "Diffusion-QL\nno noise", "cql": "CQL", "bc": "Diffusion BC",
             "nnbc": "NN BC", "pi": "PI"}          # one line wider: for method names down the side


def draw_dots(ax, measure, dataset, seeds, summary, ref_value, methods=tuple(load.METHOD_ORDER), log=False,
              lim=None, clip=None, horizontal=False, ticks=None):
    """One panel: one dataset, the methods then the PI along the category axis. clip = (lo, hi) limits the CI
    bars as drawn (success rate: 0-100 %); horizontal = methods down the side (first at the top)."""
    import style as S

    colour = {m: S.METHODS[m][1] for m in S.METHODS} | {"ql_nonoise": S.METHODS["ql"][1]}
    for i, m in enumerate(methods):
        y = seeds[(seeds["dataset"] == dataset) & (seeds["method"] == m)].sort_values("train_seed")[measure].to_numpy()
        s = summary[(summary["measure"] == measure) & (summary["dataset"] == dataset)
                    & (summary["method"] == m)].iloc[0]
        assert np.isclose(s["mean"], y.mean())
        lo, hi = s["ci_low"], s["ci_high"]
        if clip is not None:
            lo, hi = max(lo, clip[0]), min(hi, clip[1])
        if log:
            lo = max(lo, 1e-6)
        err = [[s["mean"] - lo], [hi - s["mean"]]]
        open_ = m == "ql_nonoise"
        face = "white" if open_ else colour[m]
        pos = i - 0.2 + np.linspace(-0.12, 0.12, len(y))
        dots = dict(ms=3, mfc=face, mec=colour[m] if open_ else "k", mew=0.6 if open_ else 0.35, ls="none", zorder=3)
        bar = dict(fmt="s", ms=4, mfc=face, mec="k", mew=0.45, ecolor="k", elinewidth=0.9, capsize=2.5, zorder=4)
        if horizontal:
            ax.plot(y, pos, "o", **dots)
            ax.errorbar(s["mean"], i + 0.22, xerr=err, **bar)
        else:
            ax.plot(pos, y, "o", **dots)
            ax.errorbar(i + 0.22, s["mean"], yerr=err, **bar)
    n = len(methods)
    (ax.axvline if horizontal else ax.axhline)(ref_value, color="k", lw=0.9, ls=":", zorder=2)
    ax.plot(*((ref_value, n) if horizontal else (n, ref_value)), "D", ms=4, color="k", zorder=4)
    names = (DOT_NAMES if horizontal else DOT_TICKS) | (ticks or {})     # ticks: per-figure overrides
    ticks = [names[m] for m in (*methods, "pi")]
    if horizontal:
        if log:
            ax.set_xscale("log")
        if lim is not None:
            ax.set_xlim(*lim)
        ax.set_ylim(n + 0.5, -0.6)
        ax.set_yticks(range(n + 1), ticks)
        ax.grid(axis="y", visible=False)                  # spec: no grid along a categorical axis
        ax.set_xlabel(LABELS[measure])
    else:
        if log:
            ax.set_yscale("log")
        if lim is not None:
            ax.set_ylim(*lim)
        ax.set_xlim(-0.6, n + 0.5)
        ax.set_xticks(range(n + 1), ticks)
        ax.grid(axis="x", visible=False)
        ax.set_ylabel(LABELS[measure])
    shown = summary[(summary["measure"] == measure) & (summary["dataset"] == dataset) & summary["method"].isin(methods)]
    top = (ax.get_xlim() if horizontal else ax.get_ylim())
    assert clip is not None or log or (shown["ci_high"] <= max(top) * (1 + 1e-9)).all(), f"{measure}: CI off the axis"


def dot_legend(fig, ncol=3):
    """The one legend: One training seed, Mean 95% CI, PI controller; below the figure, no frame."""
    from matplotlib.lines import Line2D

    import style as S
    handles = S.SEED_HANDLES() + [Line2D([], [], color="k", lw=0.9, ls=":", marker="D", ms=4, label="PI controller")]
    fig.legend(handles=handles, loc="outside lower center", ncol=ncol, frameon=False)


def dot_figure(measure, seeds, summary, ref_value, methods=tuple(load.METHOD_ORDER), log=False, lim=None,
               clip=None, height=3.9, width=load.COLUMN_WIDTH, target=None, ticks=None):
    """One measure, one column wide: (a) r0 above (b) r15, sharing the method axis. target = a style.py target
    (e.g. "report_column": 8 / 9 pt) instead of the 8 pt paper theme."""
    import matplotlib.pyplot as plt

    import style as S

    S.setup(target) if target else S.setup_paper()
    fig, axs = plt.subplots(2, 1, figsize=(width, height), sharex=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, hspace=0.03)
    for ax, d in zip(axs, ("r0", "r15")):
        draw_dots(ax, measure, d, seeds, summary, ref_value, methods, log, lim, clip, ticks=ticks)
        ax.set_title(S.TITLE[d])
    axs[0].tick_params(axis="x", labelbottom=False)
    dot_legend(fig)
    return fig
