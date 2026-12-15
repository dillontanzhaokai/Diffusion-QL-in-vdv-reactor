"""Figure theme for the Van de Vusse / Diffusion-QL project."""
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# ---- colours (section 3) ----
BLUE, ORANGE, YELLOW, PURPLE, GREEN, CYAN, RED = (
    "#0072BD", "#D95319", "#EDB120", "#7E2F8E", "#77AC30", "#4DBEEE", "#A2142F")
VALLEY_BAR, LIGHT_FILL, GRID, LIGHT_EDGE, BAND_EDGE, RANDOM = "#BFBFBF", "0.92", "0.87", "0.6", "0.4", "0.35"
SETPOINT_RANGE = "#CFE6C0"
BAND_ALPHA = 0.35
METHODS = {"ql": ("Diffusion-QL", BLUE), "cql": ("CQL", ORANGE),
           "bc": ("Diffusion BC", GREEN), "nnbc": ("NN BC", PURPLE)}
MARK = {"ql": "o", "cql": "s", "bc": "^", "nnbc": "D"}
TICK = {"ql": "Diffusion-\nQL", "cql": "CQL", "bc": "Diffusion\nBC", "nnbc": "NN BC"}
REGIONS = {"cold_low": ("Cold low", BLUE), "cold_high": ("Cold high", CYAN), "valley": ("Valley", VALLEY_BAR),
           "hot_low": ("Hot low", YELLOW), "hot_high": ("Hot high", RED)}
BANDS = {"cold_low": (-1, -0.5325), "cold_high": (-0.4925, -0.220), "valley": (-0.220, 0.588),
         "hot_low": (0.588, 0.7904), "hot_high": (0.8304, 1)}
ENDINGS = {"held": ("Held", GREEN), "steady error": ("Steady error", YELLOW), "moving": ("Moving", ORANGE),
           "hopping": ("Hopping", PURPLE), "valley": ("Valley", VALLEY_BAR)}
TITLE = {"r0": "(a) r0: PI data only", "r15": "(b) r15: PI data + 15% random"}
CB = r"$C_\mathrm{B}$ (mol L$^{-1}$)"
ACTION = "Action, $a$ (–)"

# ---- targets (section 1) ----
TARGETS = {"report_column": (2.88, 1.0, 600), "report_wide": (6.26, 1.25, 600),
           "slide_half": (6.0, 2.0, 300), "slide_full": (12.3, 2.0, 300)}
K = 1.0
WIDTH = 2.88
DPI = 600


def setup(target="report_column"):
    """Set the theme for one output target. Call once, before drawing."""
    global K, WIDTH, DPI
    WIDTH, K, DPI = TARGETS[target]
    plt.rcParams.update(matplotlib.rcParamsDefault)
    plt.rcParams.update({
        "font.family": "Times New Roman", "mathtext.fontset": "custom", "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic", "mathtext.bf": "Times New Roman:bold",
        "font.size": 8 * K, "axes.labelsize": 9 * K, "axes.titlesize": 9 * K, "axes.titleweight": "normal",
        "xtick.labelsize": 8 * K, "ytick.labelsize": 8 * K, "legend.fontsize": 8 * K,
        "axes.linewidth": 0.6 * K, "axes.edgecolor": "black", "axes.axisbelow": True,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5 * K,
        "axes.titlepad": 4 * K, "axes.labelpad": 2 * K,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "xtick.major.size": 2.5 * K, "ytick.major.size": 2.5 * K, "xtick.minor.size": 1.5 * K,
        "ytick.minor.size": 1.5 * K, "xtick.major.width": 0.6 * K, "ytick.major.width": 0.6 * K,
        "xtick.minor.width": 0.5 * K, "ytick.minor.width": 0.5 * K,
        "xtick.major.pad": 2.5 * K, "ytick.major.pad": 2.5 * K,
        "lines.linewidth": 1.0 * K, "patch.linewidth": 0.5 * K,
        "legend.frameon": True, "legend.fancybox": False, "legend.framealpha": 1, "legend.edgecolor": "black",
        "legend.borderpad": 0.3, "legend.labelspacing": 0.25, "legend.handletextpad": 0.5,
        "legend.handlelength": 1.4, "legend.columnspacing": 1.0,
        "axes.unicode_minus": True, "pdf.fonttype": 42, "savefig.dpi": DPI,
    })


def s(x):
    """A size from this spec (given at k = 1) at the current target."""
    return x * K


def new(height, rows=1, cols=1, sharex=True, sharey=False):
    """Figure at the full target width; stacked panels share x."""
    fig, axs = plt.subplots(rows, cols, figsize=(WIDTH, height), sharex=sharex, sharey=sharey,
                            layout="constrained")
    fig.get_layout_engine().set(w_pad=s(0.03), h_pad=s(0.03), hspace=0.03, wspace=0.03)
    return fig, axs


def legend(fig, handles, ncol):
    """The one legend of a figure: outside, centred above the top panel."""
    fig.legend(handles=handles, loc="outside upper center", ncol=ncol)


def line(color, label, **kw):
    """Legend entry for a line (pass ls, lw, marker, ms, mfc as drawn; sizes at k = 1)."""
    kw = {"lw": 1.1, **kw}
    for key in ("lw", "ms"):
        if key in kw:
            kw[key] = s(kw[key])
    return Line2D([], [], color=color, label=label, **kw)


def bands(ax):
    """Branch bands behind an action panel (alpha 0.35, no grid)."""
    for k, (lo, hi) in BANDS.items():
        ax.axhspan(lo, hi, color=REGIONS[k][1], alpha=BAND_ALPHA, lw=0)
    ax.grid(False)


def band_handles(lim=(-1, 1), peak=True):
    """Legend patches for the bands visible within the axis limits lim."""
    h = [Patch(fc=matplotlib.colors.to_rgba(c, BAND_ALPHA), ec=BAND_EDGE, label=n)
         for k, (n, c) in REGIONS.items() if BANDS[k][0] < lim[1] and BANDS[k][1] > lim[0]]
    return h + ([Patch(fc="white", ec=BAND_EDGE, label="Near a peak")] if peak else [])


def setpoint(ax, t_edges, values):
    """Setpoint as red dashed stairs; t_edges has one more entry than values."""
    ax.stairs(values, t_edges, color=RED, ls="--", lw=s(1.0), baseline=None, zorder=5)


def seeds_and_ci(ax, x, values, color):
    """Dot plot of one category: 5 seeds left, mean +/- 95 % CI right (section 8.1)."""
    y = np.asarray(values, float)
    ci = 2.776 * y.std(ddof=1) / np.sqrt(len(y))       # t(0.975, 4) for n = 5
    ax.plot(x - 0.2 + np.linspace(-0.12, 0.12, len(y)), y, "o", ms=s(3), mfc=color, mec="k", mew=s(0.35))
    ax.errorbar(x + 0.22, y.mean(), ci, fmt="s", ms=s(4), color=color, mec="k", mew=s(0.45), ecolor="k",
                elinewidth=s(0.9), capsize=s(2.5), zorder=4)
    return y.mean(), ci


SEED_HANDLES = lambda: [  # noqa: E731
    Line2D([], [], ls="", marker="o", ms=s(3), mfc=LIGHT_EDGE, mec="k", mew=s(0.35), label="One training seed"),
    Line2D([], [], ls="", marker="s", ms=s(4), mfc=LIGHT_EDGE, mec="k", mew=s(0.45), label="Mean, 95% CI")]


def mean_curve(ax, x, runs, color, marker, start):
    """Thin single seeds and the thick mean with a marker every 20 samples (sections 8.6, 8.7).
    runs: array (samples, seeds)."""
    ax.plot(x, runs, color=color, lw=s(0.4), alpha=0.5)
    ax.plot(x, runs.mean(axis=1), color=color, lw=s(1.2), marker=marker, ms=s(3.2), mfc="white", mew=s(0.9),
            markevery=(start, 20), zorder=4)


def save(fig, path):
    """Check the figure, then save PDF and PNG at exactly the target width."""
    fig.canvas.draw()
    r, box = fig.canvas.get_renderer(), fig.bbox
    unseen = set()                                      # tick labels outside the limits are never drawn
    for ax in fig.axes:
        for axis, (lo, hi) in ((ax.xaxis, sorted(ax.get_xlim())), (ax.yaxis, sorted(ax.get_ylim()))):
            unseen |= {t.label1 for t in axis.get_major_ticks() + axis.get_minor_ticks() if not lo <= t.get_loc() <= hi}
    for x in [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()] + fig.legends:
        if isinstance(x, matplotlib.text.Text):
            assert x.get_fontsize() >= 8 * K - 1e-9, (path, x.get_text(), x.get_fontsize())
        b = x.get_window_extent(r)
        if x not in unseen and b.width and (b.x0 < box.x0 - 1 or b.x1 > box.x1 + 1
                                            or b.y0 < box.y0 - 1 or b.y1 > box.y1 + 1):
            raise AssertionError(f"{path}: cut off: {getattr(x, 'get_text', lambda: 'legend')()!r}")
    fig.savefig(f"{path}.pdf")
    fig.savefig(f"{path}.png", dpi=DPI)
    plt.close(fig)


PAIR_HEIGHT = 2.55                                      # inches: two panels side by side in one column


def setup_paper():
    """Two-column paper theme (Dillon, 9 Dec): 8 pt Times, thin lines, ticks in on all sides, light grid.
    Figures are one column wide (load.COLUMN_WIDTH = 3.5 in), panels side by side, legend below without a
    frame. Used by the *_2col versions of the figures."""
    plt.rcParams.update(matplotlib.rcParamsDefault)
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "lines.linewidth": 1.0, "axes.linewidth": 0.5, "grid.linewidth": 0.4,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "pdf.fonttype": 42,
        # theme of the slide version kept: ticks in on all sides, light grid, square legend box
        "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True, "axes.unicode_minus": True,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "legend.frameon": True, "legend.fancybox": False, "legend.framealpha": 1, "legend.edgecolor": "black",
        "legend.borderpad": 0.3, "legend.labelspacing": 0.2, "legend.handletextpad": 0.4,
        "legend.handlelength": 1.6, "legend.columnspacing": 0.8,
    })
