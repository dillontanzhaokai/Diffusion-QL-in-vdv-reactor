"""
Train Diffusion-QL (or diffusion behaviour cloning) on a fixed offline dataset.

    python 02_train.py --config configs/vdv_track_4pi_r15_ql.yaml
    python 02_train.py --config configs/vdv_track_4pi_r15_ql.yaml --seed 1      (same config, another seed)

Reads the config, loads the dataset it names, trains, and writes everything to
results/<name>_seed<seed>/ : a copy of the config, metrics.csv and the network checkpoints.
This script never touches a simulator; evaluation is a separate script.
"""

import argparse

import common

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True, help="path to a YAML file in configs/")
parser.add_argument("--seed", type=int, default=None, help="override the seed in the config")
args = parser.parse_args()

config = common.load_config(args.config)
if args.seed is not None:
    config["seed"] = args.seed

device = common.pick_device()
common.set_seed(config["seed"])
run_dir = common.make_run_dir(config)            # writes the config actually used (with the seed)

data = common.load_dataset(config["dataset"], config["reward_scale"])
state_dim, action_dim = data["observations"].shape[1], data["actions"].shape[1]
print(f"device: {device} | dataset: {config['dataset']} ({len(data['rewards'])} transitions, "
      f"state_dim {state_dim}, action_dim {action_dim}) | results: {run_dir}")

agent = common.build_agent(config, state_dim, action_dim, device)
common.train_agent(agent, data, config, run_dir, device)
print(f"done. Metrics and checkpoints are in {run_dir}")
