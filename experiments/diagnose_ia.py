"""Diagnose whether an IA experiment actually contains enough synchronous contention.

Run from project root:

    python experiments/diagnose_ia.py --config configs/conflict.yaml --episodes 20
    python experiments/diagnose_ia.py --config configs/conflict_stress.yaml --episodes 20

This does not train. It samples the current untrained policy and reports how
often IA is actually invoked.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from utils.config_loader import load_config
from utils.seed import set_global_seed
from envs.mec_dag_env import MecDagEnv
from envs.featurizer import Featurizer
from models.policies import build_policy
from coordinators.intention_arbitration import build_coordinator
from coordinators.learned_arbitration import build_learned_coordinator


def build(mode, env, cfg, seed):
    policy = build_policy("gat_ppo", env, cfg)
    if mode == "heuristic":
        return build_coordinator(policy, cfg, seed=seed)
    if mode == "learned":
        return build_learned_coordinator(policy, cfg, seed=seed)
    return policy


def diagnose(cfg_path, mode, episodes, seed, device):
    cfg = load_config(cfg_path)
    cfg["seed"] = seed
    set_global_seed(seed)
    torch.manual_seed(seed)

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    env = MecDagEnv(cfg, seed=seed)
    feat = Featurizer(cfg)
    policy = build(mode, env, cfg, seed)
    policy.to_device(device)

    decision_epochs = 0
    total_ready = 0
    max_ready = 0
    conflict_epochs = 0
    overflow_tasks = 0
    coord_decisions = 0
    env_projections = 0

    ready_hist = []

    for _ in range(episodes):
        env.reset()
        done = False
        while not done:
            obs = feat(env)
            r = len(obs.ready_tids)
            decision_epochs += 1
            total_ready += r
            max_ready = max(max_ready, r)
            ready_hist.append(r)

            actions, *_ = policy.step(obs)
            _, _, _, done, info = env.step(actions)
            env_projections += int(info.get("projected_count", 0))

            st = getattr(policy, "last_stats", None)
            if st is not None:
                overflow_tasks += int(st.n_overflow)
                if st.n_overflow > 0:
                    conflict_epochs += 1

            rec = getattr(policy, "last_coord_record", None)
            if rec:
                coord_decisions += len(rec.get("decisions", []))

    ready = np.asarray(ready_hist, dtype=np.float64)
    q50, q90, q95 = np.percentile(ready, [50, 90, 95]) if len(ready) else (0, 0, 0)

    print(f"\nmode={mode}")
    print(f"config={cfg_path}")
    print(f"episodes={episodes}")
    print(f"decision_epochs={decision_epochs}")
    print(f"avg_ready={total_ready / max(decision_epochs, 1):.3f}")
    print(f"max_ready={max_ready}")
    print(f"ready_p50/p90/p95={q50:.1f}/{q90:.1f}/{q95:.1f}")
    print(f"conflict_epochs={conflict_epochs}")
    print(f"conflict_epoch_rate={conflict_epochs / max(decision_epochs, 1):.4f}")
    print(f"overflow_tasks={overflow_tasks}")
    print(f"overflow_per_epoch={overflow_tasks / max(decision_epochs, 1):.4f}")
    print(f"coord_decisions={coord_decisions}")
    print(f"coord_decisions_per_epoch={coord_decisions / max(decision_epochs, 1):.4f}")
    print(f"env_projection_count={env_projections}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/conflict.yaml")
    ap.add_argument("--mode", choices=["none", "heuristic", "learned"],
                    default="learned")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    diagnose(args.config, args.mode, args.episodes, args.seed, args.device)


if __name__ == "__main__":
    main()
