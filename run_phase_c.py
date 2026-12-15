"""
Every training run of the main comparison, in two Kaggle sessions.

    python run_phase_c.py --session 1      NN BC, diffusion BC, then CQL            (about 3-4 h on a T4)
    python run_phase_c.py --session 2      Diffusion-QL                             (about 9 h on a T4)
    python run_phase_c.py --list           print the runs of both sessions and stop

{Diffusion-QL, diffusion BC, NN BC, CQL} x {vdv_track_4pi_r15, vdv_track_4pi_r0} x seeds 0-4:
40 runs, all on the datasets shipped in the zip (seed 0 re-run too, 26 Nov).

What it does, in order:
 1. Checks that the two datasets came with the code (made once on the laptop and packed in the
    zip, so every session trains on the same files); stops if one is missing.
 2. Runs 02_train.py for each run of the session, one after another, with --seed.
 3. Skips a run whose metrics.csv already reaches its last step, so a session that was cut short
    can simply be started again. (A run cut short restarts from step 0: 02_train.py cannot resume.)
 4. Gives each run a time budget (minutes, by method). A run that reaches it is stopped; its
    checkpoints so far (every 5,000 steps) are kept. No new run starts once the session has used
    SESSION_HOURS, so the session ends before Kaggle's 12-hour limit.
 5. Appends one line per run to results/phase_c_log_session<N>.csv: method, seed, status,
    minutes, last step. One log per session, so the two sessions can run at the same time and
    both results zips can be unzipped into the repo root without one log overwriting the other.
    The first CQL line gives CQL's speed on the GPU (not measured before).

Exit code 0 if every run finished or was skipped; 1 otherwise (the log says which).
"""

import argparse
import csv
import json
import subprocess
import sys
import time
from datetime import datetime, timezone

import yaml

import common

SEEDS = [0, 1, 2, 3, 4]
DATASETS = ["r15", "r0"]          # 4 PI + 15 % random; 4 PI + 0 % random
DONE_EARLIER = set()   # seed 0 is re-run too, on the shipped datasets (Dillon, 26 Nov; old runs in results/superseded/)
BUDGET_MIN = {"cql": 45, "nnbc": 15, "bc": 20, "ql": 75}   # per run; T4 estimates 10-20 / 2 / 2 / 53 min
SESSION_HOURS = 11.0                            # Kaggle stops a session at 12 h
# Session 1: the quick runs first (minutes each), so they finish even if CQL turns out slow; the
# first CQL line in the log then gives CQL's GPU speed, still within the first hour.
SESSIONS = {1: ["nnbc", "bc", "cql"], 2: ["ql"]}


def runs_of(session):
    """(config name, seed) for every run of a session, in the order they are run."""
    out = []
    for method in SESSIONS[session]:
        for seed in SEEDS:
            if (method, seed) in DONE_EARLIER:
                continue
            for d in DATASETS:
                out.append((f"vdv_track_4pi_{d}_{method}", seed))
    return out


def finished(name, seed):
    """True if this run's metrics.csv already reaches the config's total_steps."""
    cfg = common.load_config(common.ROOT / "configs" / f"{name}.yaml")
    metrics = common.ROOT / "results" / f"{name}_seed{seed}" / "metrics.csv"
    if not metrics.exists():
        return False
    rows = list(csv.DictReader(open(metrics, encoding="utf-8")))
    return bool(rows) and int(rows[-1]["step"]) >= cfg["train"]["total_steps"]


def last_step(name, seed):
    metrics = common.ROOT / "results" / f"{name}_seed{seed}" / "metrics.csv"
    if not metrics.exists():
        return 0
    rows = list(csv.DictReader(open(metrics, encoding="utf-8")))
    return int(rows[-1]["step"]) if rows else 0


def check_datasets():
    """The datasets come with the code (made once by 01_generate_datasets.py), so
    every session trains on the same files. Stop if one is missing rather than regenerate it.
    Prints each file's content checksum, to compare with NOTES.md (26 Nov)."""
    for d in DATASETS:
        folder = common.ROOT / "datasets" / f"vdv_track_4pi_{d}"
        if not (folder / "transitions.npz").exists():
            raise SystemExit(f"{folder / 'transitions.npz'} is missing: make it with 01_generate_datasets.py")
        sha = json.loads((folder / "settings.json").read_text(encoding="utf-8"))["content_sha256"]
        print(f"dataset vdv_track_4pi_{d}: content sha256 {sha[:16]}...", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", type=int, choices=[1, 2])
    parser.add_argument("--list", action="store_true", help="print the runs and stop")
    parser.add_argument("--max-minutes-per-run", type=float, default=None,
                        help="override every run's budget (only for testing)")
    args = parser.parse_args()

    if args.list or args.session is None:
        for s in SESSIONS:
            r = runs_of(s)
            print(f"session {s}: {len(r)} runs: " + ", ".join(f"{n.replace('vdv_track_4pi_', '')} s{seed}" for n, seed in r))
        return 0

    check_datasets()
    start, failed, not_run = time.time(), [], []
    log_path = common.ROOT / "results" / f"phase_c_log_session{args.session}.csv"
    log_path.parent.mkdir(exist_ok=True)
    new_log = not log_path.exists()
    for name, seed in runs_of(args.session):
        if finished(name, seed):
            print(f"skip {name} seed {seed}: already finished", flush=True)
            continue
        left_min = SESSION_HOURS * 60 - (time.time() - start) / 60
        if left_min < 5:
            not_run.append(f"{name} seed {seed}")
            continue
        method = name.rsplit("_", 1)[1]
        budget = min(args.max_minutes_per_run or BUDGET_MIN[method], left_min)
        print(f"\n=== {name} seed {seed} (budget {budget:.0f} min, session time left {left_min:.0f} min) ===", flush=True)
        t0 = time.time()
        try:
            code = subprocess.run([sys.executable, "-u", "02_train.py", "--config", f"configs/{name}.yaml",
                                   "--seed", str(seed)], cwd=common.ROOT, timeout=budget * 60).returncode
            status = "finished" if code == 0 else f"crashed (exit {code})"
        except subprocess.TimeoutExpired:
            status = "stopped at time budget"
        minutes = (time.time() - t0) / 60
        step = last_step(name, seed)
        print(f"--> {name} seed {seed}: {status}, {minutes:.1f} min, last step {step}", flush=True)
        if status != "finished":
            failed.append(f"{name} seed {seed}: {status}")
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new_log:
                w.writerow(["utc", "session", "run", "seed", "status", "minutes", "last_step"])
                new_log = False
            w.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"), args.session, name, seed,
                        status, f"{minutes:.1f}", step])

    print(f"\nsession {args.session} done in {(time.time() - start) / 3600:.2f} h")
    for line in failed:
        print("NOT FINISHED:", line)
    for line in not_run:
        print("NOT STARTED (session time used up):", line)
    return 0 if not failed and not not_run else 1


if __name__ == "__main__":
    sys.exit(main())
