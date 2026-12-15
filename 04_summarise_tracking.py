"""
Tables and figures comparing the trained tracking policies with the reference controllers.

    python 04_summarise_tracking.py            (both datasets: r15 and r0)

Run after 03_evaluate.py. Everything is measured from step logs (one row per step: state, action,
reward, next state), so every policy and every reference goes through the same calculation:
    policies     results/<group>_<method>_seed<s>/eval_step50000_log.csv   (written by 03_evaluate.py)
    references   results/tracking_references/<name>_log.csv                (computed here once, then reused)
        PI             Roy's four PI controllers, one per branch, no action noise
        PI unclamped   the same four PI controllers without their branch limits (action anywhere in [-1, 1])
        feedforward    the true steady-state action for the current setpoint on a hot branch; no feedback
        best constant  the best single action held all episode, chosen on these same 20 episodes
                       (so it is a slightly optimistic reference)
        random         a new uniform random action in [-1, 1] every step (RNG seed 0); the low anchor of
                       a normalised score
Both datasets use the same task settings (checked), so one set of references serves both.

Measures (averaged over the 20 episodes of a run):
    cost             -mean reward per step; also for the 15 hot and the 5 cold starts separately
    IAE, settled, effort   Roy's tracking_metrics
    share_*          share of steps with the action in each region (they add up to 1):
                     cold_low, cold_high, valley, hot_low, hot_high, near_peak (within 0.02 of a peak)
    valley_last_hour share of valley steps in the last hour of each setpoint (2 h each): mostly
                     excludes transients, so it shows where the policy stays
    switches         times per episode the action moves to a different branch; valley and near-peak
                     steps are skipped. (03_evaluate.py's branch_switches splits the valley between
                     cold_high and hot_low at its bottom, so a small wobble there counts as a switch.)
Valley = between the two peaks, steady C_B more than 2 % below the lowest setpoint (2 % is the
"settled" band): no setpoint can be held there.

95 % CI over the 5 training seeds: mean +- 2.776 x std / sqrt(5). A seed is one sample.

Writes, in results/: tracking_runs.csv (every run and reference), tracking_summary_<group>.csv and
tracking_summary_<group>.png (one per dataset).
"""

import csv
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

import common

sys.path.insert(0, str(common.ROOT / "reactor"))  # the reactor model files
import vdv_control as C                          # noqa: E402
import vdv_cstr_env as E                         # noqa: E402

GROUPS = ("vdv_track_4pi_r15", "vdv_track_4pi_r0")
METHODS = {"ql": "Diffusion-QL", "cql": "CQL", "bc": "diffusion BC", "nnbc": "NN BC"}
N_RUN_SEEDS, T_CRITICAL = 5, 2.776               # Student t, 95 %, 4 degrees of freedom
SEEDS = [100_000 + e for e in range(20)]         # the evaluation episodes of 03_evaluate.py
COLD_SEEDS = (100_010, 100_011, 100_012, 100_013, 100_019)    # start at 332-366 K; the other 15 at 378-409 K
REGIONS = ("cold_low", "cold_high", "valley", "hot_low", "hot_high", "near_peak")
results = common.ROOT / "results"
ref_dir = results / "tracking_references"

settings = [json.loads((common.ROOT / "datasets" / g / "settings.json").read_text(encoding="utf-8"))["env"] for g in GROUPS]
assert settings[0] == settings[1], "the two datasets have different task settings: they need separate references"
env, _ = common.make_env(settings[0])

# ---- action regions ----
limits = {b: C.branch_limits(env.params, env.TK, b) for b in C.BRANCHES}


def steady_cb(a):
    """Steady-state C_B when scaled action a is held."""
    return float(E.model.steady_state(float(E.a_to_D(a)), env.TK, env.params)[1])


valley_level = 0.98 * settings[0]["setpoint_range"][0]
VALLEY = (brentq(lambda a: steady_cb(a) - valley_level, *limits["cold_high"]),     # C_B falls through the level ...
          brentq(lambda a: steady_cb(a) - valley_level, *limits["hot_low"]))       # ... and rises back through it


def region(a):
    if VALLEY[0] < a < VALLEY[1]:
        return "valley"
    for b, (lo, hi) in limits.items():
        if lo <= a <= hi:
            return b
    return "near_peak"


# ---- step logs ----
LOG_COLUMNS = ("seed", "step", "T", "setpoint", "action", "reward", "next_C_B")


def read_log(path):
    """A step log as arrays of shape (20 episodes, 120 steps)."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    log = {k: np.array([float(r[k]) for r in rows]).reshape(len(SEEDS), env.n_steps) for k in LOG_COLUMNS}
    assert (log["seed"][:, 0] == SEEDS).all(), f"{path}: unexpected episode seeds"
    return log


def run_reference(policy, reset_policy=None):
    """Run a controller on the 20 episodes; returns log rows with the same columns as 03_evaluate.py's."""
    rows = []
    for seed in SEEDS:
        obs, _ = env.reset(seed=seed)
        if reset_policy is not None:
            reset_policy(env, obs)
        for k in range(env.n_steps):
            state = env.obs_to_physical(obs)
            a = float(policy(obs))
            obs, reward, _, _, info = env.step([a])
            numbers = [k * env.dt, *state[:3], info["setpoint"], a, info["D"], reward, *info["state"]]
            rows.append([seed, k, *(f"{x:.8g}" for x in numbers), region(a)])
    return rows


def reference_log(name, policy, reset_policy=None):
    """A reference's step log: read if it exists, otherwise run and save it."""
    path = ref_dir / f"{name}_log.csv"
    if not path.exists():
        rows = run_reference(policy, reset_policy)
        ref_dir.mkdir(exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["seed", "step", "time_h", "C_A", "C_B", "T", "setpoint", "action", "D", "reward",
                             "next_C_A", "next_C_B", "next_T", "branch"])
            writer.writerows(rows)
        print(f"computed reference {name}", flush=True)
    return read_log(path)


def measure(log):
    """Every measure of one run (or reference), averaged over its episodes."""
    cold = np.isin(log["seed"][:, 0], COLD_SEEDS)
    cost = -log["reward"].mean(axis=1)
    labels = np.array([[region(a) for a in episode] for episode in log["action"]])
    roy = [C.tracking_metrics(log["next_C_B"][e], log["setpoint"][e], log["action"][e], env.dt) for e in range(len(SEEDS))]
    switches = []
    for episode in labels:
        on = [x for x in episode if x not in ("valley", "near_peak")]
        switches.append(sum(x != y for x, y in zip(on[:-1], on[1:])))
    per_setpoint = int(round(settings[0]["setpoint_hold"] / env.dt))               # 40 steps
    last_hour = (np.arange(env.n_steps) % per_setpoint) >= per_setpoint - int(round(1.0 / env.dt))
    return {"cost": cost.mean(), "cost_hot_starts": cost[~cold].mean(), "cost_cold_starts": cost[cold].mean(),
            "IAE": np.mean([r["IAE"] for r in roy]), "settled": np.mean([r["settled"] for r in roy]),
            "effort": np.mean([r["effort"] for r in roy]), "switches": np.mean(switches),
            **{f"share_{x}": np.mean(labels == x) for x in REGIONS},
            "valley_last_hour": np.mean(labels[:, last_hour] == "valley"),
            "T_above_395K": np.mean(log["T"] > 395), "T_below_370K": np.mean(log["T"] < 370)}


# ---- references ----
def feedforward(branch):
    return lambda obs: C.local_model(env.params, env.TK, round(float(env.obs_to_physical(obs)[3]), 4), branch)[0]


# A class because it is Roy's PIController with one change: after the usual reset it widens the
# action limits from its branch (between peak and valley) to the whole action range. Same gains,
# same start action; only the branch limits go. Roy's file is not edited.
class UnclampedPI(C.PIController):
    def reset(self, env, obs):
        super().reset(env, obs)
        self.lo, self.hi = float(env.action_space.low[0]), float(env.action_space.high[0])


references = {}
for b in C.BRANCHES:
    pi = C.PIController(b)
    references[f"PI {b}"] = measure(reference_log(f"pi_{b}", pi.act, pi.reset))
for b in C.BRANCHES:                             # one PI, free to cross peaks and the valley
    pi = UnclampedPI(b)
    references[f"PI {b} unclamped"] = measure(reference_log(f"pi_{b}_unclamped", pi.act, pi.reset))
for b in ("hot_low", "hot_high"):
    references[f"feedforward {b}"] = measure(reference_log(f"feedforward_{b}", feedforward(b)))
done = sorted(ref_dir.glob("constant_*_log.csv"))
if done:
    best = float(done[0].stem.split("_")[1])
else:
    print("searching for the best constant action...", flush=True)

    def score(a):
        return np.mean([float(r[9]) for r in run_reference(lambda obs: a)])      # column 9 = reward

    tried = {a: score(a) for a in np.round(np.arange(-1.0, 1.001, 0.05), 2)}      # coarse grid ...
    a0 = max(tried, key=tried.get)
    tried.update({a: score(a) for a in np.round(np.arange(a0 - 0.04, a0 + 0.041, 0.01), 2)})   # ... then fine
    best = float(max(tried, key=tried.get))
references[f"best constant ({best:+.2f})"] = measure(reference_log(f"constant_{best:+.2f}", lambda obs: best))
# Uniform random policy (Dillon, 10 Dec): the "bad" anchor R_low of a normalised score (D4RL convention). A fresh action from U(-1, 1) at every step; one generator with seed 0 runs through
# the 20 episodes in order, so the saved log is reproducible.
_random_actions = np.random.default_rng(0)
references["random"] = measure(reference_log("random", lambda obs: _random_actions.uniform(-1.0, 1.0)))

# ---- policies: one row per run, then mean and CI over the seeds ----
runs, table = {}, {}
for g in GROUPS:
    for m in METHODS:
        runs[g, m] = [measure(read_log(results / f"{g}_{m}_seed{s}" / "eval_step50000_log.csv")) for s in range(N_RUN_SEEDS)]
        for s in range(N_RUN_SEEDS):             # the log must give the scores 03_evaluate.py reported
            j = json.loads((results / f"{g}_{m}_seed{s}" / "eval_step50000.json").read_text(encoding="utf-8"))
            assert abs(runs[g, m][s]["cost"] + j["mean_reward_per_step"]) < 1e-5
            assert abs(runs[g, m][s]["IAE"] - j["IAE"]) < 1e-4 and abs(runs[g, m][s]["settled"] - j["settled"]) < 1e-9
        table[g, m] = {k: (np.mean(v), T_CRITICAL * np.std(v, ddof=1) / np.sqrt(N_RUN_SEEDS))
                       for k in runs[g, m][0] for v in [[r[k] for r in runs[g, m]]]}
keys = list(next(iter(references.values())))

with open(results / "tracking_runs.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["dataset", "policy", "seed", *keys])
    for (g, m), rows in runs.items():
        writer.writerows([g, METHODS[m], s, *(f"{r[k]:.6g}" for k in keys)] for s, r in enumerate(rows))
    writer.writerows(["-", name, "-", *(f"{r[k]:.6g}" for k in keys)] for name, r in references.items())

print(f"\nvalley: {VALLEY[0]:+.3f} < action < {VALLEY[1]:+.3f} (steady C_B below {valley_level:.4f} mol/L)")
for g in GROUPS:
    with open(results / f"tracking_summary_{g}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["policy", "n_seeds", *(x for k in keys for x in (f"{k}_mean", f"{k}_ci95"))])
        for m in METHODS:
            writer.writerow([METHODS[m], N_RUN_SEEDS, *(f"{x:.6g}" for k in keys for x in table[g, m][k])])
        for name, r in references.items():       # one controller, no training seeds: no CI
            writer.writerow([name, 1, *(x for k in keys for x in (f"{r[k]:.6g}", ""))])
    print(f"\n{g}\n{'policy':26s} {'cost':>15s} {'hot starts':>15s} {'cold starts':>15s} {'IAE':>6s} {'settled':>8s} {'effort':>7s} "
          f"{'switch':>7s} {'valley':>7s} {'(last h)':>8s}")
    for m in METHODS:
        t = table[g, m]
        costs = " ".join(f"{t[k][0]:7.3f}+-{t[k][1]:6.3f}" for k in ("cost", "cost_hot_starts", "cost_cold_starts"))
        print(f"{METHODS[m]:26s} {costs} {t['IAE'][0]:6.3f} {t['settled'][0]:8.0%} {t['effort'][0]:7.2f} {t['switches'][0]:7.2f} "
              f"{t['share_valley'][0]:7.1%} {t['valley_last_hour'][0]:8.1%}")
    for name, r in references.items():
        costs = " ".join(f"{r[k]:15.3f}" for k in ("cost", "cost_hot_starts", "cost_cold_starts"))
        print(f"{name:26s} {costs} {r['IAE']:6.3f} {r['settled']:8.0%} {r['effort']:7.2f} {r['switches']:7.2f} "
              f"{r['share_valley']:7.1%} {r['valley_last_hour']:8.1%}")

# ---- figure per dataset: cost (left) and where each policy operates (right) ----
# Colours: the validated categorical order of Roy's dataset plots, one per branch, fixed; valley purple.
colors = {"cold_low": "#2a78d6", "cold_high": "#eb6834", "valley": "#835de5", "hot_low": "#1baf7a", "hot_high": "#eba913",
          "near_peak": "#c9c8c1"}
surface, ink, muted, grid_c = "#fcfcfb", "#52514e", "#898781", "#e1e0d9"
plt.rcParams.update({"figure.facecolor": surface, "axes.facecolor": surface, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.labelcolor": ink, "xtick.color": muted, "ytick.color": ink,
                     "text.color": ink, "font.size": 9, "axes.titlelocation": "left"})
for g in GROUPS:
    names = [*METHODS.values(), *references]
    y = np.arange(len(names))[::-1].astype(float)
    y[:len(METHODS)] += 0.6                      # a gap between the trained policies and the references
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 2.4 + 0.33 * len(names)), sharey=True)
    for yi, m in zip(y, METHODS):
        mean, ci = table[g, m]["cost"]
        low = max(mean - ci, 0.011)              # a log axis cannot show zero or negative values
        ax.plot([low, mean + ci], [yi, yi], color=ink, lw=2, solid_capstyle="butt")
        if mean - ci <= 0.011:                   # the interval goes off the axis
            ax.plot(low, yi, marker="<", color=ink, ms=6)
        seed_costs = [r["cost"] for r in runs[g, m]]
        ax.plot(seed_costs, [yi] * N_RUN_SEEDS, "o", ms=6, mfc="none", mec="#2a78d6", mew=1.2)
        ax.plot(mean, yi, "D", ms=8, color=ink, mec=surface, mew=1.5)
        ax.text(max(mean + ci, *seed_costs) * 1.12, yi, f"{mean:.3f} ± {ci:.3f}", va="center", fontsize=8)
    for yi, r in zip(y[len(METHODS):], references.values()):
        ax.plot(r["cost"], yi, "s", ms=7, color=muted)
        ax.text(r["cost"] * 1.12, yi, f"{r['cost']:.3f}", va="center", fontsize=8)
    ax.plot([], [], "D", color=ink, label="mean of 5 seeds")
    ax.plot([], [], color=ink, lw=2, label="95 % CI")
    ax.plot([], [], "o", mfc="none", mec="#2a78d6", label="one seed")
    ax.plot([], [], "s", color=muted, label="reference")
    ax.legend(ncol=4, frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), handletextpad=0.4, columnspacing=1.2)
    ax.set_xscale("log")
    ax.set(yticks=y, yticklabels=names, xlim=(0.01, max(40, 4 * max(r["cost"] for r in references.values()))), xlabel="tracking cost = -mean reward per step (log scale, lower is better)")
    ax.set_title(f"{g}: tracking cost", pad=26)
    ax.grid(axis="x", color=grid_c)
    ax.set_axisbelow(True)
    left = np.zeros(len(names))
    for x in REGIONS:
        share = np.array([*(table[g, m][f"share_{x}"][0] for m in METHODS), *(r[f"share_{x}"] for r in references.values())])
        ax2.barh(y, share, left=left, color=colors[x], height=0.6, edgecolor=surface, linewidth=1.5, label=x.replace("near_peak", "near peak"))
        left += share
    ax2.set(xlim=(0, 1), xlabel="share of steps with the action in each region")
    ax2.set_title("where each policy operates", pad=26)
    ax2.legend(ncol=6, frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), handlelength=1, handletextpad=0.4, columnspacing=1)
    ax2.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(results / f"tracking_summary_{g}.png", dpi=140)
    plt.close(fig)
print(f"\nsaved tracking_runs.csv and tracking_summary_<group>.csv / .png in {results}")
