"""
Phase D, stage D: do the evaluation results make physical sense?

    python 06_review_trajectories.py               (under 1 min)
    python 06_review_trajectories.py --replay      (also re-simulates every log; about 1.5 min more)

Run after 03_evaluate.py and 04_summarise_tracking.py. Reads their step logs only; no policy is run.

1. Physical checks (the script stops if one fails), on the 40 runs and the 7 references:
     same start states and setpoints in every log; each row's next state = the next row's state;
     reward and dilution rate agree with the row; concentrations >= 0 and C_A + C_B <= feed;
     where the hot-regime action is steady for an hour, C_B = the model's steady state for it;
     --replay: the logged actions, put through the simulator again, give the logged states.
2. How each setpoint ends (3 setpoints x 20 episodes per run). One label each:
     held          |error| within 2 % of the setpoint for the whole last 30 min
     valley        not held, and the action is in the valley for most of the last hour
     hopping       not held, and the action changes branch in the last hour
     moving        not held, C_B still changes by more than 1 % of the setpoint in the last 30 min
     steady error  not held, and none of the above: C_B sits (almost) still at the wrong value
   The first label that applies, in this order.
   Stricter than Roy's "settled", which is true when the LAST step of the setpoint is inside 2 %.
3. Regime at the end of each episode, and the cold starts one by one against the PI controllers.

Writes, in results/trajectory_review/:
    setpoint_endings.csv, cold_starts.csv
    endings/<r15|r0>_<hot|cold>.png                how the setpoints end, per method
and (see trajectory_figures.py):
    results/trajectories/<method>_<r15|r0>_step50000_ep<seed>_<hotstart|coldstart>[_seeds].png
        every method at step 50,000, all 20 episodes
    results/trajectory_comparisons/methods_<r15|r0>_ep<seed>_<...>_<C_B|action|T>.png
        the four methods side by side on episodes 100000 (first hot start) and 100010 (first cold start)
Figures are not committed to git.
"""

import csv
import json
import sys
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common
import trajectory_figures as TF

sys.path.insert(0, str(common.ROOT / "reactor"))  # the reactor model files
import vdv_control as C                          # noqa: E402
import vdv_cstr_env as E                         # noqa: E402

GROUPS = ("vdv_track_4pi_r15", "vdv_track_4pi_r0")
METHODS = {"ql": "Diffusion-QL", "cql": "CQL", "bc": "diffusion BC", "nnbc": "NN BC"}
REFERENCES = {"pi_hot_low": "PI hot_low", "pi_hot_high": "PI hot_high", "pi_cold_low": "PI cold_low", "pi_cold_high": "PI cold_high"}
COLD = [10, 11, 12, 13, 19]                      # cold-start episodes (seeds 100010-13, 100019); the other 15 start hot
VALLEY = (-0.220, 0.588)                         # as printed by 04_summarise_tracking.py
ENDINGS = ("held", "steady error", "moving", "hopping", "valley")
N_SEG, HOUR, HALF = 40, 20, 10                   # steps per setpoint, in 1 h, in 30 min
T_HOT = 385                                      # K: between the cold (341-371 K) and hot (396-408 K) operating points
results = common.ROOT / "results"
out = results / "trajectory_review"
out.mkdir(exist_ok=True)
settings = json.loads((common.ROOT / "datasets" / GROUPS[0] / "settings.json").read_text(encoding="utf-8"))["env"]
env, _ = common.make_env(settings)
assert env.n_steps == 3 * N_SEG and abs(HOUR * env.dt - 1) < 1e-9
limits = {b: C.branch_limits(env.params, env.TK, b) for b in C.BRANCHES}


def region(a):
    if VALLEY[0] < a < VALLEY[1]:
        return "valley"
    return next((b for b, (lo, hi) in limits.items() if lo <= a <= hi), "near_peak")


def read_log(path):
    """A step log as arrays of shape (20 episodes, 120 steps)."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]).reshape(20, env.n_steps) for k in rows[0] if k != "branch"}


# key = (group, method, training seed); the references have group "reference"
logs = {(g, m, s): read_log(results / f"{g}_{m}_seed{s}" / "eval_step50000_log.csv")
        for g in GROUPS for m in METHODS for s in range(5)}
logs.update({("reference", p.stem[:-4], 0): read_log(p) for p in sorted((results / "tracking_references").glob("*_log.csv"))})

# ---- 1. physical checks ----
first = next(iter(logs.values()))
steady_errors = []
for key, l in logs.items():
    assert np.array_equal(l["setpoint"], first["setpoint"]), key
    for k in ("C_A", "C_B", "T"):
        assert np.array_equal(l[k][:, 0], first[k][:, 0]), f"{key}: different start"
        assert np.abs(l["next_" + k][:, :-1] - l[k][:, 1:]).max() < 2e-5, f"{key}: next state is not the next row's state"
    assert np.abs(l["reward"] + ((l["next_C_B"] - l["setpoint"]) / 0.1) ** 2).max() < 2e-5, key
    assert np.abs(E.a_to_D(l["action"]) / l["D"] - 1).max() < 1e-6 and np.abs(l["action"]).max() <= 1, key
    assert min(l["next_C_A"].min(), l["next_C_B"].min()) >= 0 and (l["next_C_A"] + l["next_C_B"]).max() <= env.params.cA0, key
    for e in range(20):
        for k in range(3):
            w = slice(k * N_SEG + N_SEG - HOUR, (k + 1) * N_SEG)
            a = l["action"][e, w]
            if np.ptp(a) < 0.002 and l["T"][e, w].min() > 390:       # hot regime only: the cold one can need over 1 h
                cb_ss = E.model.steady_state(float(E.a_to_D(a.mean())), env.TK, env.params)[1]
                steady_errors.append(abs(l["next_C_B"][e, w][-1] - cb_ss))
assert max(steady_errors) < 0.005, max(steady_errors)
print(f"physical checks passed on {len(logs)} logs; {len(steady_errors)} steady hot hours end within "
      f"{max(steady_errors):.5f} mol/L of the model's steady state")
if "--replay" in sys.argv:
    worst = 0.0
    for key, l in logs.items():
        for e in range(20):
            env.reset(seed=100_000 + e)
            for t in range(env.n_steps):
                state = env.step([l["action"][e, t]])[4]["state"]
                worst = max(worst, abs(state[0] - l["next_C_A"][e, t]), abs(state[1] - l["next_C_B"][e, t]), abs(state[2] - l["next_T"][e, t]))
    assert worst < 1e-4, worst
    print(f"replay: logged states reproduced, worst difference in C_A, C_B or T {worst:.1e}")


# ---- 2. how each setpoint ends ----
def ending(l, e, k):
    """(label, region of most of the last hour) for setpoint k of episode e."""
    w = slice(k * N_SEG + N_SEG - HOUR, (k + 1) * N_SEG)
    cb, sp = l["next_C_B"][e, w], l["setpoint"][e, w]
    labels = [region(a) for a in l["action"][e, w]]
    main = Counter(labels).most_common(1)[0][0]
    on = [x for x in labels if x not in ("valley", "near_peak")]
    if np.abs(cb / sp - 1)[-HALF:].max() <= 0.02:
        return "held", main
    if labels.count("valley") > HOUR / 2:
        return "valley", main
    if any(x != y for x, y in zip(on[:-1], on[1:])):
        return "hopping", main
    return ("moving" if np.ptp(cb[-HALF:] / sp[-HALF:]) > 0.01 else "steady error"), main


def review(group, method):
    """Shares of endings (all / hot / cold starts), held share per seed, per region, end regime."""
    seeds = range(1) if group == "reference" else range(5)
    count = {"all": Counter(), "hot": Counter(), "cold": Counter()}
    by_region, held_region, offset, held_by_seed = Counter(), Counter(), [], []
    end_hot = {"hot": [], "cold": []}
    for s in seeds:
        l = logs[group, method, s]
        n_held = 0
        for e in range(20):
            kind = "cold" if e in COLD else "hot"
            for k in range(3):
                label, main = ending(l, e, k)
                n_held += label == "held"
                count["all"][label] += 1
                count[kind][label] += 1
                by_region[main] += 1
                held_region[main] += label == "held"
                w = slice(k * N_SEG + N_SEG - HOUR, (k + 1) * N_SEG)
                offset.append(abs(np.mean(l["next_C_B"][e, w] / l["setpoint"][e, w] - 1)))
            end_hot[kind].append(l["T"][e, -HOUR:].mean() > T_HOT)
        held_by_seed.append(n_held / 60)
    n = sum(by_region.values())
    return {"share": {k: {x: c[x] / sum(c.values()) for x in ENDINGS} for k, c in count.items()},
            "region": {r: (m / n, held_region[r] / m) for r, m in by_region.most_common()},
            "offset": float(np.median(offset)), "held_by_seed": np.array(held_by_seed),
            "end_hot": {k: float(np.mean(v)) for k, v in end_hot.items()}}


table = {(g, m): review(g, m) for g in GROUPS for m in METHODS}
table.update({("reference", r): review("reference", r) for r in REFERENCES})
with open(out / "setpoint_endings.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["group", "policy", "starts", *ENDINGS, "held_ci95", "median_abs_offset_last_hour", "ends_hot"])
    for (g, m), r in table.items():
        h = r["held_by_seed"]
        ci = f"{2.776 * h.std(ddof=1) / 5 ** 0.5:.4f}" if len(h) == 5 else ""
        for kind in ("all", "hot", "cold"):
            writer.writerow([g, m, kind, *(f"{r['share'][kind][x]:.4f}" for x in ENDINGS),
                             *((ci, f"{r['offset']:.5f}", "") if kind == "all" else ("", "", f"{r['end_hot'][kind]:.3f}"))])
for g in (*GROUPS, "reference"):
    print(f"\n{g}: how the setpoints end")
    for (gg, m), r in table.items():
        if gg == g:
            h = r["held_by_seed"]
            ci = f" +- {2.776 * h.std(ddof=1) / 5 ** 0.5:4.0%}" if len(h) == 5 else ""
            print(f"  {m:13s} held {h.mean():4.0%}{ci}  " + "  ".join(f"{x} {r['share']['all'][x]:.0%}" for x in ENDINGS[1:])
                  + f" | offset {r['offset']:.2%} | ends hot: hot starts {r['end_hot']['hot']:.0%}, cold starts {r['end_hot']['cold']:.0%}")
            print("                in each region (share, of which held): " + ", ".join(f"{k} {a:.0%}, {b:.0%}" for k, (a, b) in r["region"].items()))

# ---- 3. cold starts, one by one ----
rows = []
for key_group, names in (("reference", REFERENCES), *((g, METHODS) for g in GROUPS)):
    for m, name in names.items():
        ls = [l for (g, mm, s), l in logs.items() if g == key_group and mm == m]
        rows.append([name if key_group == "reference" else f"{key_group.split('_')[-1]} {name}",
                     *(np.mean([-l["reward"][e].mean() for l in ls]) for e in COLD),
                     *(np.mean([l["T"][e, -HOUR:].mean() > T_HOT for l in ls]) for e in COLD)])
with open(out / "cold_starts.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["policy", *(f"cost_{100000 + e}" for e in COLD), *(f"ends_hot_{100000 + e}" for e in COLD)])
    writer.writerows([r[0], *(f"{x:.4f}" for x in r[1:])] for r in rows)
print("\ncold starts: mean cost per episode (policies: mean of 5 training seeds); start T "
      + ", ".join(f"{first['T'][e, 0]:.0f}" for e in COLD) + " K")
print(" " * 22 + "".join(f"{100000 + e:>9d}" for e in COLD) + f"{'mean':>9s}")
for r in rows:
    print(f"  {r[0]:20s}" + "".join(f"{x:9.3f}" for x in r[1:6]) + f"{np.mean(r[1:6]):9.3f}   ends hot: " + ", ".join(f"{x:.0%}" for x in r[6:]))

# ---- figures (not in git; remade from the step logs) ----
floors = {m: TF.reward_floor(m) for m in METHODS}       # one cumulative-reward axis per method
end_colors = {"held":"#1baf7a", "steady error": "#eba913", "moving": "#eb6834", "hopping": "#2a78d6", "valley": "#835de5"}
for g in GROUPS:
    lines = [(g, m, METHODS[m]) for m in METHODS] + [("reference", r, REFERENCES[r]) for r in REFERENCES]
    y = np.arange(len(lines))[::-1].astype(float)
    y[:4] += 0.5                                 # a gap between the trained policies and the references
    for kind, text in (("hot", "15 hot starts"), ("cold", "5 cold starts")):
        fig, ax = plt.subplots(figsize=(8, 4.4))
        left = np.zeros(len(lines))
        for x in ENDINGS:
            v = np.array([table[gg, m]["share"][kind][x] for gg, m, _ in lines])
            ax.barh(y, v, left=left, color=end_colors[x], height=0.62, edgecolor=TF.SURFACE, linewidth=1.5, label=x)
            for yi, vi, li in zip(y, v, left):
                if vi >= 0.06:
                    ax.text(li + vi / 2, yi, f"{vi:.0%}", ha="center", va="center", fontsize=8, color="#1a1a19")
            left += v
        ax.set(xlim=(0, 1), xlabel="share of setpoints", yticks=y, yticklabels=[n for *_, n in lines])
        ax.set_title(f"{g}: how the setpoints end, {text}", pad=24)
        ax.tick_params(axis="y", length=0)
        ax.legend(ncol=5, frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), handlelength=1, columnspacing=1)
        fig.tight_layout()
        (out / "endings").mkdir(exist_ok=True)
        fig.savefig(out / "endings" / f"{TF.short(g)}_{kind}.png", dpi=140)
        plt.close(fig)

    # every episode at the final checkpoint
    for m in METHODS:
        for e in range(20):
            TF.save_episode(f"{m}_{TF.short(g)}_step50000", f"{METHODS[m]}, {TF.short(g)}, step 50,000",
                            [logs[g, m, s] for s in range(5)], e, floors[m])
    # the four methods side by side: one quantity, one episode per figure
    for e in TF.COMPARE_EPISODES:
        for q in TF.QUANTITIES:
            TF.save_grid(f"methods_{TF.short(g)}_{TF.episode_name(e)}_{q}.png", f"{g}, step 50,000",
                         [(METHODS[m], [logs[g, m, s] for s in range(5)]) for m in METHODS], e, q)
print(f"\nsaved in {out}, {TF.SINGLE} and {TF.COMPARE}")
