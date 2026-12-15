"""
Load the raw logs in MainTrajectoryLogs/ as pandas tables, plus the project's standard measures.
Not an entry point: the fig_*.py scripts (and explore notebooks) import it.

    import load
    df = load.steps()          # every evaluation step: one row per control step (about 550,000 rows)
    tr = load.training()       # every training log: one row per 5,000 training steps (400 rows)
    ep = load.episodes(df)     # one row per episode: cost, held, valley share
    s  = load.per_seed(ep)     # one row per training seed: the episode measures averaged
    load.mean_ci(s, ["method", "dataset", "checkpoint", "sampler"], "cost")   # mean and 95 % CI over seeds

MainTrajectoryLogs/ is made by 05_collect_trajectory_logs.py and is never written to here.
The first steps() call reads all 4,600 files (about 2 minutes) and keeps a copy in
analysis/cache/steps.pkl; later calls read the copy in about a second. The copy is remade when
the number of files in MainTrajectoryLogs/ changes, or with steps(refresh=True).

Columns added from the file names (the rest are the raw log columns, unchanged):
    method       ql (Diffusion-QL), bc (diffusion BC), nnbc (NN BC), cql (CQL)
    dataset      r15, r0
    train_seed   training seed 0-4: ONE SAMPLE for confidence intervals
    episode      evaluation episode = environment seed 100000-100019 (also the log's "seed" column)
    checkpoint   training step of the networks (5,000-50,000 for ql; 50,000 for the others)
    sampler      noise (the method's normal evaluation) or nonoise (ablation, ql only)
    cold_start   True for the 5 cold-start episodes
Inside the logs, "step" is the control step in the episode (0-119, 3 min each).
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent          # repo root
LOGS = ROOT / "MainTrajectoryLogs"
CACHE = Path(__file__).resolve().parent / "cache"
FIGURES = Path(__file__).resolve().parent / "figures"

# ---- the project's definitions: keep these so new numbers match the reported ones ----
COLD_EPISODES = (100_010, 100_011, 100_012, 100_013, 100_019)   # start at 332-366 K; the other 15 at 378-409 K
VALLEY = (-0.220, 0.588)          # actions between the peaks where no setpoint can be held (04_summarise_tracking.py)
STEPS_PER_SETPOINT = 40           # 2 h of 3-min steps; 3 setpoints per episode
HELD_STEPS, HELD_BAND = 10, 0.02  # held = |C_B / setpoint - 1| <= 2 % over the whole last 30 min (10 steps)
T_CRITICAL = 2.776                # Student t, 95 %, 4 degrees of freedom (5 training seeds)
STEP_H = 0.05                     # one control step = 3 min
JUMP_TOL_MMOL = 0.25              # jump = change in the slope of C_B above this (mmol/L per step), Table 01
JUMP_FROM_STEP = 21               # jumps counted from 1 h after each setpoint change (kink k uses C_B(k-2..k))
HOT_BRANCHES = ("hot_low", "hot_high")
# Action bands (7 Dec): Roy's branch limits (vdv_control.branch_limits, as computed in
# 04_summarise_tracking.py) with the valley cut out of cold_high and hot_low. The gaps (-0.532 to -0.492 and
# 0.790 to 0.830) are the two C_B peaks.
ACTION_BANDS = {"cold_low": (-1.0, -0.532), "cold_high": (-0.492, VALLEY[0]), "valley": VALLEY,
                "hot_low": (VALLEY[1], 0.790), "hot_high": (0.830, 1.0)}
BAND_COLOURS = {"cold_low": "#2a78d6", "cold_high": "#eb6834", "valley": "#835de5",     # as 04_summarise_tracking.py
                "hot_low": "#1baf7a", "hot_high": "#eba913"}
D_LO, D_HI = 0.5, 60.0            # 1/h: the environment maps action a in [-1, 1] to D on a log scale (vdv_cstr_env.a_to_D)


def a_to_D(a):
    """Scaled action -> dilution rate (1/h): D = D_LO (D_HI / D_LO)^((a + 1) / 2), as vdv_cstr_env.a_to_D."""
    return D_LO * (D_HI / D_LO) ** ((np.asarray(a) + 1.0) / 2.0)


METHOD_NAMES = {"ql": "Diffusion-QL", "cql": "CQL", "bc": "diffusion BC", "nnbc": "NN BC"}

# ---- one look for every figure (call use_style() before plotting) ----
COLUMN_WIDTH = 3.5                # inches: one column of a two-column journal page. EVERY figure is drawn at
                                  # this width (its final printed size), at most 2 panels per row, so the
                                  # font sizes below are the printed sizes (paper body text: 11 pt)
FS_TITLE = 11                     # panel headers "(a) ..."
FS_LABEL = 10                     # axis labels
FS_TICK = 9                       # tick labels
FS_LEGEND = 9                     # legends
FS_NOTE = 8                       # text inside a panel (reference-line labels, values, arrows)
FS_CAPTION = 8                    # caption printed under the PNG
METHOD_ORDER = ("ql", "cql", "bc", "nnbc")
DATASET_NAMES = {"r15": "4 PI + 15 % random (r15)", "r0": "4 PI only (r0)"}
DATASET_COLOURS = {"r15": "#0072B2", "r0": "#D55E00"}      # Okabe-Ito blue / vermillion (colourblind-safe)
GREY = "#6E6E6E"
STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": FS_LABEL, "axes.labelsize": FS_LABEL, "axes.titlesize": FS_TITLE,
    "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK, "legend.fontsize": FS_LEGEND,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "xtick.major.size": 3, "ytick.major.size": 3,
    "ytick.minor.size": 1.8, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.0, "legend.frameon": False,
    # maths ($C_\mathrm{B}$) in the same font as the text: italic symbols, upright \mathrm and digits
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold", "mathtext.default": "it",
    "pdf.fonttype": 42, "svg.fonttype": "none",
}


def use_style():
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update(STYLE)


STEP_FILE = re.compile(r"(ql|bc|nnbc|cql)_(r15|r0)_seed(\d+)_ep(\d+)_step(\d+)_(noise|nonoise)\.csv")
TRAIN_FILE = re.compile(r"(ql|bc|nnbc|cql)_(r15|r0)_seed(\d+)_training_metrics\.csv")


def steps(refresh=False):
    """Every evaluation step of every run as one table (see the module docstring for the columns)."""
    files = sorted(f for f in LOGS.glob("*.csv") if STEP_FILE.fullmatch(f.name))
    assert files, f"no step logs in {LOGS}: run 05_collect_trajectory_logs.py first"
    cache = CACHE / "steps.pkl"
    if cache.exists() and not refresh:
        df = pd.read_pickle(cache)
        if df.attrs.get("n_files") == len(files):
            return df
    parts = []
    for f in files:
        method, dataset, seed, episode, checkpoint, sampler = STEP_FILE.fullmatch(f.name).groups()
        part = pd.read_csv(f)
        assert len(part) == 120 and (part["seed"] == int(episode)).all(), f"{f.name}: unexpected content"
        part.insert(0, "method", method)
        part.insert(1, "dataset", dataset)
        part.insert(2, "train_seed", int(seed))
        part.insert(3, "episode", int(episode))
        part.insert(4, "checkpoint", int(checkpoint))
        part.insert(5, "sampler", sampler)
        parts.append(part)
    df = pd.concat(parts, ignore_index=True)
    df["cold_start"] = df["episode"].isin(COLD_EPISODES)
    df.attrs["n_files"] = len(files)
    CACHE.mkdir(exist_ok=True)
    df.to_pickle(cache)
    return df


def training():
    """Every training log (metrics.csv of each run) as one table: method, dataset, train_seed, then
    step, bc_loss, ql_loss, critic_loss, q_data_mean, q_data_min, q_data_max (NaN without a critic)."""
    parts = []
    for f in sorted(LOGS.glob("*_training_metrics.csv")):
        method, dataset, seed = TRAIN_FILE.fullmatch(f.name).groups()
        part = pd.read_csv(f)
        part.insert(0, "method", method)
        part.insert(1, "dataset", dataset)
        part.insert(2, "train_seed", int(seed))
        parts.append(part)
    assert parts, f"no training logs in {LOGS}: run 05_collect_trajectory_logs.py first"
    return pd.concat(parts, ignore_index=True)


RUN_KEYS = ["method", "dataset", "train_seed", "checkpoint", "sampler"]


def episodes(df):
    """One row per episode: cost (-mean reward per step), held (share of its 3 setpoints held) and
    share_valley (share of steps with the action in the valley)."""
    ep_keys = RUN_KEYS + ["episode"]
    # held: for each setpoint (segment), the largest relative error over its last 30 min
    last = df[(df["step"] % STEPS_PER_SETPOINT) >= STEPS_PER_SETPOINT - HELD_STEPS]
    last = last.assign(error=(last["next_C_B"] / last["setpoint"] - 1).abs(), segment=last["step"] // STEPS_PER_SETPOINT)
    segment_held = last.groupby(ep_keys + ["segment"])["error"].max() <= HELD_BAND
    held = segment_held.groupby(ep_keys).mean().rename("held")
    # cost and valley share: averages over the episode's 120 steps
    out = df.assign(cost=-df["reward"], in_valley=df["action"].between(*VALLEY, inclusive="neither"))
    out = out.groupby(ep_keys + ["cold_start"]).agg(cost=("cost", "mean"), share_valley=("in_valley", "mean"))
    return out.reset_index().merge(held.reset_index(), on=ep_keys)


def add_kink(table, keys):
    """Add kink_mmol = |(C(k) - C(k-1)) - (C(k-1) - C(k-2))| x 1000, C = next_C_B, within each episode (the
    change in C_B's step-to-step slope: a smooth curve bends gradually, a jump from a change in D bends it
    sharply), and jump_window = steps JUMP_FROM_STEP-39 of each setpoint (57 per episode). `table` must be
    sorted by step within each group of `keys`."""
    slope = table.groupby(keys)["next_C_B"].diff()
    table["kink_mmol"] = (slope - slope.groupby([table[k] for k in keys]).shift(1)).abs() * 1000
    table["jump_window"] = (table["step"] % STEPS_PER_SETPOINT) >= JUMP_FROM_STEP
    return table


def jumps_pct(table, keys, tol=JUMP_TOL_MMOL):
    """Per episode (keys must include "episode"): share (%) of the jump window's steps with kink_mmol > tol.
    Hot starts only: on a slow cold start C_B can still be rising smoothly after 1 h, and that bend would
    count; cold-start episodes are left out (NaN once merged). Needs add_kink first."""
    w = table[table["jump_window"] & ~table["episode"].isin(COLD_EPISODES)]
    assert w["kink_mmol"].notna().all()
    return w.groupby(keys)["kink_mmol"].apply(lambda x: (x > tol).mean() * 100)


def tracking_measures(df):
    """One row per episode (RUN_KEYS + episode) with the standard measures:
    iae                 sum of |next_C_B - setpoint| x 0.05 h (mol h/L)
    ss_abs_error_mmol   mean |error| over the last 30 min (HELD_STEPS) of each setpoint (mmol/L)
    ss_offset_mmol      mean signed error over the same steps (mmol/L; + = above the setpoint)
    ss_jumps_pct        jumps in C_B, hot starts only (jumps_pct; NaN for cold starts)
    switches            times the action moves to a different branch; valley and near-peak ("none") steps
                        skipped (the "switches" of 04_summarise_tracking.py)
    share_hot_pct       share of steps with the action on a hot branch (hot_low, hot_high), x 100
    Plus cost, held and share_valley from episodes()."""
    keys = RUN_KEYS + ["episode"]
    d = df.sort_values(keys + ["step"]).copy()
    d["error"] = d["next_C_B"] - d["setpoint"]
    d = add_kink(d, keys)
    ss = d[(d["step"] % STEPS_PER_SETPOINT) >= STEPS_PER_SETPOINT - HELD_STEPS]
    g = d.groupby(keys)

    def switches(ep):
        on = ep.loc[(ep["branch"] != "none") & ~ep["action"].between(*VALLEY, inclusive="neither"), "branch"].to_numpy()
        return int((on[1:] != on[:-1]).sum())

    out = pd.DataFrame({
        "iae": g["error"].apply(lambda e: e.abs().sum() * STEP_H),
        "ss_abs_error_mmol": ss.groupby(keys)["error"].apply(lambda e: e.abs().mean() * 1000),
        "ss_offset_mmol": ss.groupby(keys)["error"].mean() * 1000,
        "ss_jumps_pct": jumps_pct(d, keys),
        "switches": g[["branch", "action"]].apply(switches),
        "share_hot_pct": g["branch"].apply(lambda b: b.isin(HOT_BRANCHES).mean() * 100),
    }).reset_index()
    return episodes(df).merge(out, on=keys)


def per_seed(ep, measures=("cost", "held", "share_valley")):
    """Average each training seed's 20 episodes: one row per run (the unit for confidence intervals)."""
    return ep.groupby(RUN_KEYS)[list(measures)].mean().reset_index()


def _add_caption(fig, caption, gap=0.12, size=FS_CAPTION):
    r"""Print the caption under the figure as one block, wrapped to the figure's width (measured).
    "Figure N." is set in bold. Maths in the caption ($C_\mathrm{B}$) must not contain spaces.
    gap: inches between the plot and the caption."""
    dpi = fig.dpi
    fig.set_dpi(300)                                        # measure at the PNG's dpi: at 100 dpi text measures ~8 % wide
    fig.canvas.draw()                                       # fixes the layout before measuring
    renderer = fig.canvas.get_renderer()
    width_px = fig.get_figwidth() * fig.dpi
    label, _, body = caption.partition(". ")                # "Figure 1", rest of the caption
    body = re.sub(r"\((\w), (\w)\)", r"(\1,\2)".replace(",", ", "), body)   # keep "(a, b)" on one line (no-break space)
    words = [r"$\mathbf{" + label.replace(" ", r"\ ") + ".}$"] + body.split(" ")
    text = fig.text(0, -gap / fig.get_figheight(), "", fontsize=size, va="top", ha="left", linespacing=1.3)
    lines, line = [], ""
    for word in words:
        trial = f"{line} {word}".strip()
        text.set_text(trial)
        if line and text.get_window_extent(renderer).width > width_px:
            lines.append(line)
            line = word
        else:
            line = trial
    lines.append(line)
    text.set_text("\n".join(lines))
    fig.set_dpi(dpi)


def spread_labels(positions, min_gap):
    """Label positions moved apart just enough that neighbours are at least min_gap apart, each
    group of crowded labels centred on its own data. positions and min_gap in the same units
    (e.g. log10 of the value on a log axis). Returns a list in the input order."""
    order = np.argsort(positions)
    groups = [[positions[i]] for i in order]                # merge neighbours until none overlap
    while True:
        layout = [np.mean(g) + (np.arange(len(g)) - (len(g) - 1) / 2) * min_gap for g in groups]
        for k in range(len(groups) - 1):
            if layout[k + 1][0] - layout[k][-1] < min_gap - 1e-12:
                groups[k:k + 2] = [groups[k] + groups[k + 1]]
                break
        else:
            break
    flat = np.concatenate(layout)
    out = np.empty(len(positions))
    out[order] = flat
    return list(out)


def _write_workbook(path, sheets):
    """Each table on its own sheet, in the given order: bold header, frozen top row, fitted widths.
    Numbers are kept at full precision (Excel shows them rounded; click a cell for every digit)."""
    from openpyxl.styles import Font
    from openpyxl.utils import get_column_letter
    with pd.ExcelWriter(path, engine="openpyxl") as xl:
        for sheet, table in sheets.items():
            table.to_excel(xl, sheet_name=sheet, index=False)
            ws = xl.sheets[sheet]
            ws.freeze_panes = "A2"
            for cell in ws[1]:
                cell.font = Font(bold=True)
            for i, col in enumerate(table.columns, start=1):
                longest = max([len(str(col))] + [len(f"{v:.6g}" if isinstance(v, float) else str(v)) for v in table[col]])
                ws.column_dimensions[get_column_letter(i)].width = min(longest + 2, 60)


def save_figure(fig, script, data=None, caption=None, notes=None):
    """Save a numbered figure under the script's own name. analysis/figNN_<name>.py writes, in
    analysis/figures/:
        figNN_<name>.pdf              vector, no caption (the paper sets its own)
        figNN_<name>.png              300 dpi, with the caption printed under the plot (for reading)
        figNN_<name>_data.xlsx        data: {sheet name: table}, the processed numbers behind the plot
        figNN_<name>_data_notes.txt   notes: sources, filters, formulas, and what every column means
        figNN_<name>_caption.txt      the caption as plain text
    Call as load.save_figure(fig, __file__, SHEETS, CAPTION, NOTES)."""
    name = Path(script).stem
    assert re.fullmatch(r"fig\d{2}_\w+", name), f"{name}: figure scripts are named figNN_<name>.py"
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf")
    written = [".pdf", ".png"]
    if data is not None:
        _write_workbook(FIGURES / f"{name}_data.xlsx", data)
        written.append("_data.xlsx")
    if notes is not None:
        (FIGURES / f"{name}_data_notes.txt").write_text(notes.strip() + "\n", encoding="utf-8")
        written.append("_data_notes.txt")
    if caption is not None:
        written.append("_caption.txt")
    if caption is None:
        fig.savefig(FIGURES / f"{name}.png", dpi=300)
    else:
        caption = re.sub(r"[ \t\r\n]+", " ", caption).strip()    # one line; keeps no-break spaces
        plain = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", caption).replace("$", "")   # $C_\mathrm{B}$ -> C_B
        (FIGURES / f"{name}_caption.txt").write_text(plain + "\n", encoding="utf-8")
        _add_caption(fig, caption)
        fig.savefig(FIGURES / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    print(f"saved {FIGURES / name}: " + ", ".join(written))


def ci_working(table, by, measure):
    """Like mean_ci, with every step of the calculation kept, for the data workbooks:
    n, mean, sd (sample, n-1), se = sd / sqrt(n), t (95 %, n-1 dof), ci95 = t * se, ci_low, ci_high."""
    g = table.groupby(by)[measure]
    out = g.agg(n="count", mean="mean", sd="std").reset_index()
    assert (out["n"] == 5).all(), "expected 5 training seeds per group (T_CRITICAL assumes 5)"
    out["se"] = out["sd"] / np.sqrt(out["n"])
    out["t"] = T_CRITICAL
    out["ci95"] = out["t"] * out["se"]
    out["ci_low"] = out["mean"] - out["ci95"]
    out["ci_high"] = out["mean"] + out["ci95"]
    return out


def mean_ci(table, by, measure):
    """Mean and 95 % CI half-width over training seeds (mean +- 2.776 sd / sqrt(n)), grouped by `by`.
    `table` must have one row per training seed (use per_seed first), never one row per episode."""
    g = table.groupby(by)[measure]
    out = g.agg(mean="mean", sd="std", n="count").reset_index()
    out["ci95"] = T_CRITICAL * out["sd"] / np.sqrt(out["n"])
    assert (out["n"] == 5).all(), "expected 5 training seeds per group (T_CRITICAL assumes 5)"
    return out.drop(columns="sd")
