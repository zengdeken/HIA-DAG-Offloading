"""Run the four rule baselines and tabulate greedy episode metrics over seeds.

Usage:
    python experiments/run_rule_baselines.py --config configs/small.yaml --seeds 0 1 2

Use this to re-check the calibration claim (no single rule policy dominates)
whenever environment parameters change.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from baselines import RULE_POLICIES, run_episode
from envs.mec_dag_env import MecDagEnv
from utils.config_loader import load_config

KEYS = ["makespan", "avg_completion_time", "weighted_cost",
        "mean_app_reward", "deadline_violation_ratio", "edge_load_balance_cv"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/small.yaml")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = ap.parse_args()

    cfg = load_config(args.config)
    header = f"{'policy':<14}" + "".join(f"{k[:12]:>21}" for k in KEYS)
    print(header)
    print("-" * len(header))
    for P in RULE_POLICIES:
        vals = []
        for s in args.seeds:
            env = MecDagEnv(cfg, seed=s)
            m, _ = run_episode(env, P())
            vals.append([m[k] for k in KEYS])
        arr = np.asarray(vals)
        mean, std = arr.mean(0), arr.std(0)
        cells = "".join(f"{mu:>14.3f} ±{sd:>6.3f}" for mu, sd in zip(mean, std))
        print(f"{P.name:<14}{cells}")


if __name__ == "__main__":
    main()
