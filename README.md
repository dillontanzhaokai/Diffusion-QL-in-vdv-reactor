# Diffusion-QL for reactor control with multiple optimal operating points

Code and results for a final-year research project (Imperial College London, Chemical Engineering):

> Does a diffusion-based offline RL policy (Diffusion-QL, Wang et al., 2023) do better than standard
> offline methods when more than one action is optimal for the same state, and how does its learned
> critic judge actions in those cases?

The test case is a purpose-built variant of the Van de Vusse CSTR with **two C_B peaks**, so every
setpoint in the tracking range can be held at four operating points (two per temperature regime).
It is *not* the Klatt & Engell benchmark; its parameters were changed on purpose to make the
optimal action multimodal. The task is dynamic setpoint tracking with one manipulated variable
(the dilution rate), reward −((C_B − setpoint) / 0.1)².

Four offline methods are trained on two datasets, 5 training seeds each, 50,000 steps:
Diffusion-QL, diffusion behaviour cloning, Gaussian (NN) behaviour cloning, and continuous CQL.

## Layout

Numbered scripts at the root are the pipeline, run in order; everything else is imported by them.

| Path | What it is |
|---|---|
| `01_generate_datasets.py`, `dataset_configs/` | Step 1: make the two offline datasets |
| `02_train.py` | Step 2: train one run (one method, dataset and seed) |
| `03_evaluate.py` | Step 3: evaluate one run at one checkpoint |
| `04_summarise_tracking.py` | Step 4: reference controllers (PI, feedforward, best constant, random) and summary tables |
| `05_collect_trajectory_logs.py` | Step 5: split the step logs into one file per episode (`MainTrajectoryLogs/`) for the figures |
| `06_review_trajectories.py` | Optional: physical checks of every log; trajectory plots per method, dataset, episode and seed |
| `analysis/fig05_…` to `fig09_…` | Step 7: the paper figures, numbered as in the paper |
| `run_phase_c.py` | Runs step 2 for all 40 runs of the comparison (it does not evaluate them) |
| `reactor/` | Reactor model, Gymnasium environment and PI controllers (`vdv_model.py`, `vdv_cstr_env.py`, `vdv_control.py`) |
| `agents/` | Diffusion-QL and diffusion BC from Wang et al. (see Attribution) |
| `baselines/gaussian.py` | NN (Gaussian) BC and continuous CQL |
| `ablations/diffusion_nonoise.py` | Diffusion-QL sampler without noise at the denoising steps (evaluation only) |
| `common.py`, `trajectory_figures.py`, `utils/`, `analysis/` helpers | Shared code: configs, datasets, run folders, replay sampling, plotting |
| `configs/` | The 8 training configs (4 methods × 2 datasets) |
| `results/` | One folder per run (method, dataset, seed): config, training metrics, evaluation results and step logs for every evaluated checkpoint; plus the reference controllers' logs and summary tables |

Not in the repository: the datasets and anything the scripts remake (figures, `MainTrajectoryLogs/`,
`analysis/cache/`). The trained networks at 50,000 steps (actor and, where the method has one, critic,
for all 40 runs) are a separate download: `checkpoints_step50000.zip` on the
[Releases page](https://github.com/dillontanzhaokai/Diffusion-QL-in-vdv-reactor/releases).
Unzip it in the repository root; the files land in their run folders under `results/`, where
`03_evaluate.py` finds them.

**Datasets.** `vdv_track_4pi_r0`: 400 episodes from four PI controllers, one per operating point.
`vdv_track_4pi_r15`: the same, with 15 % of the episodes from random (APRBS) actions.
Each episode is 6 h, with a new setpoint (0.93–1.06 mol/L) every 2 h.

## Setup

Python 3.13 with [uv](https://docs.astral.sh/uv/):

```
uv sync
```

The code picks CPU or CUDA automatically. All commands below are run from the repository root.

## Reproducing the paper figures from the committed results

The step logs of every evaluated checkpoint are committed, so the figures need no training:

```
uv run python 05_collect_trajectory_logs.py
uv run python analysis/fig05_cumulative_reward_per_method.py
uv run python analysis/fig06_branch_share_per_method.py
uv run python analysis/fig07_reward_vs_checkpoint_ql.py
uv run python analysis/fig08_episode_seeds_overlaid_ql_cql.py
uv run python analysis/fig09_input_tv_per_method.py
```

Figures are written to `analysis/figures/`, each with an `.xlsx` workbook of the plotted numbers.

| Paper figure | Script | Output file |
|---|---|---|
| Fig 5: cumulative reward over the average episode | `analysis/fig05_cumulative_reward_per_method.py` | `fig05_cumulative_reward_per_method_2col` |
| Fig 6: share of actions on each operating branch | `analysis/fig06_branch_share_per_method.py` | `fig06_branch_share_per_method` |
| Fig 7: mean reward per step against training steps | `analysis/fig07_reward_vs_checkpoint_ql.py` | `fig07_reward_vs_checkpoint_ql_2col` |
| Fig 8: example episode, normal sampler vs no noise | `analysis/fig08_episode_seeds_overlaid_ql_cql.py` | `fig08_episode_seeds_overlaid_ql_1col` / `_fullwidth` |
| Fig 9: total input variation | `analysis/fig09_input_tv_per_method.py` | `fig09_input_tv_per_method` |

Script numbers match the paper's figure numbers (Figs 1–4: reactor and dataset figures, to be added).

Statistics: each training seed's 20 evaluation episodes are averaged first; means and 95 %
confidence intervals (t, 4 degrees of freedom) are then taken over the 5 seed means.

## Rerunning the experiments

1. Datasets (about 1 min each; bit-for-bit the same as the ones used):

   ```
   uv run python 01_generate_datasets.py dataset_configs/vdv_track_4pi_r0.yaml
   uv run python 01_generate_datasets.py dataset_configs/vdv_track_4pi_r15.yaml
   ```

2. Train and evaluate one run (about 50 min for Diffusion-QL on a T4 GPU; very slow on a CPU):

   ```
   uv run python 02_train.py --config configs/vdv_track_4pi_r15_ql.yaml --seed 0
   uv run python 03_evaluate.py --run results/vdv_track_4pi_r15_ql_seed0 --step 50000
   uv run python 03_evaluate.py --run results/vdv_track_4pi_r15_ql_seed0 --step 50000 --critic-episodes 0 --sampler nonoise
   ```

   `run_phase_c.py` trains every run of the comparison (8 configs × 5 seeds); each run is then evaluated
   with `03_evaluate.py` (Diffusion-QL at every checkpoint, with both samplers; the other methods at 50,000 steps).

3. References and summary tables: `uv run python 04_summarise_tracking.py`.
4. Episode files for the figures: `uv run python 05_collect_trajectory_logs.py`, then the figure scripts above.
5. Optional physical checks and trajectory plots: `uv run python 06_review_trajectories.py`.

Evaluation uses the same 20 episodes (seeds 100,000–100,019) for every method and reference.

## Attribution

- `agents/` (Diffusion-QL and diffusion BC) is from Zhendong Wang, Jonathan J. Hunt and Mingyuan Zhou,
  *Diffusion Policies as an Expressive Policy Class for Offline Reinforcement Learning*, ICLR 2023,
  <https://github.com/Zhendong-Wang/Diffusion-Policies-for-Offline-RL>, Apache License 2.0
  (`agents/LICENSE`). Changes: the import of the original logging module was removed from
  `agents/bc_diffusion.py` and `agents/ql_diffusion.py`, and the D4RL / MuJoCo code was not used;
  the algorithms are unchanged. `utils/data_sampler.py` and `utils/utils.py` come from the same repository.
- `baselines/gaussian.py` (continuous CQL) follows the algorithm and default settings of CORL's
  single-file CQL (<https://github.com/tinkoff-ai/CORL>, Apache License 2.0); it was written for this
  project, not copied.
