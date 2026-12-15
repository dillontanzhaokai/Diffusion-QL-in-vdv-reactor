"""
Copy every evaluation step log (one file per episode) and every training log into one folder,
for Dillon's own analysis.

    python 05_collect_trajectory_logs.py

Reads   results/vdv_track_4pi_<r15|r0>_<method>_seed<s>/eval_step<N>[_nonoise]_log.csv
        (written by 03_evaluate.py: 20 episodes x 120 steps in one file)
Writes  MainTrajectoryLogs/<method>_<dataset>_seed<s>_ep<episode>_step<N>_<noise|nonoise>.csv
        e.g. ql_r15_seed0_ep100010_step50000_noise.csv
Reads   results/vdv_track_4pi_<r15|r0>_<method>_seed<s>/metrics.csv   (training log, written by 02_train.py)
Writes  MainTrajectoryLogs/<method>_<dataset>_seed<s>_training_metrics.csv   (copied unchanged)
        One row per 5,000 training steps: losses (averaged over the 5,000 steps) and the critic's Q on
        a batch of dataset pairs (a snapshot; NaN for bc and nnbc, which have no critic).

Only raw logs: no summaries, no figures, no reference controllers. The rows are copied as
text, unchanged (same columns and numbers as the source); each file keeps the header.

Name parts:
    method      ql (Diffusion-QL), bc (diffusion BC), nnbc (NN BC), cql (CQL)
    dataset     r15 (vdv_track_4pi_r15), r0 (vdv_track_4pi_r0)
    seed<s>     training seed, 0-4
    ep<e>       evaluation episode = the environment seed, 100000-100019 (the "seed" column).
                Cold starts: 100010, 100011, 100012, 100013, 100019; the other 15 start hot.
    step<N>     training checkpoint (5,000-50,000 for ql; 50,000 only for the others)
    noise       the method's normal evaluation. For ql and bc: the usual sampler, with noise at
                each denoising step. For nnbc and cql there is no noise at all (tanh of the
                Gaussian mean); "noise" only means "normal evaluation" there.
    nonoise     the ablation: Diffusion-QL drawn without the per-step noise (ql only).

Inside each file, "seed" is the episode's environment seed and "step" the control step in the
episode (0-119, 3 min each), not the training seed or checkpoint.

MainTrajectoryLogs/ is ignored by git (most logs before step 50,000 are local only). Rerun this
script after new evaluations; existing copies are overwritten.
"""

import re
import shutil

import common

SRC = common.ROOT / "results"
OUT = common.ROOT / "MainTrajectoryLogs"
RUN = re.compile(r"vdv_track_4pi_(r15|r0)_(ql|bc|nnbc|cql)_seed(\d+)")
LOG = re.compile(r"eval_step(\d+)(_nonoise)?_log\.csv")
EPISODES, STEPS = 20, 120                        # per log: evaluation episodes, steps per episode

OUT.mkdir(exist_ok=True)
n_logs = n_files = n_metrics = 0
for run in sorted(SRC.iterdir()):
    m = RUN.fullmatch(run.name)
    if not m:
        continue
    dataset, method, seed = m.groups()
    metrics = run / "metrics.csv"
    assert metrics.exists(), f"{run.name}: no metrics.csv"
    shutil.copyfile(metrics, OUT / f"{method}_{dataset}_seed{seed}_training_metrics.csv")
    n_metrics += 1
    for log in sorted(run.glob("eval_step*_log.csv")):
        k = LOG.fullmatch(log.name)
        if not k:                                # e.g. a _raw_log.csv: not part of this collection
            print(f"skipped {run.name}/{log.name}")
            continue
        step, nonoise = k.groups()
        header, *rows = log.read_text(encoding="utf-8").splitlines()
        assert header.startswith("seed,step,"), f"{log}: unexpected header"
        assert len(rows) == EPISODES * STEPS, f"{log}: {len(rows)} rows, expected {EPISODES * STEPS}"
        episodes = {}
        for row in rows:
            episodes.setdefault(row.split(",", 1)[0], []).append(row)
        assert len(episodes) == EPISODES and all(len(r) == STEPS for r in episodes.values()), f"{log}: bad episodes"
        for ep, ep_rows in episodes.items():
            name = f"{method}_{dataset}_seed{seed}_ep{ep}_step{step}_{'nonoise' if nonoise else 'noise'}.csv"
            (OUT / name).write_text("\n".join([header, *ep_rows]) + "\n", encoding="utf-8")
            n_files += 1
        n_logs += 1

print(f"{n_logs} step logs -> {n_files} episode files, and {n_metrics} training logs, in {OUT}")
