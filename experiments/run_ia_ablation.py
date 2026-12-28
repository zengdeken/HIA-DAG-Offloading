"""Phase-3 ablation: does the Intention-Arbitration coordinator help under
contention? Trains the proposed backbone with and without IA on the
conflict-pressure scenario and tabulates greedy-eval metrics over seeds.

Usage:
    python experiments/run_ia_ablation.py --config configs/conflict.yaml \
        --iters 150 --seeds 0 1 2

Expected story: gat_ppo+ia lowers edge_load_balance_cv (less herding),
makespan and deadline_violation_ratio relative to bare gat_ppo, at equal or
better mean_app_reward.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from utils.config_loader import load_config
from utils.seed import set_global_seed

KEYS = ["makespan", "avg_completion_time", "weighted_cost",
        "mean_app_reward", "app_cost_std", "max_app_cost", "completion_p90",
        "deadline_violation_ratio", "edge_load_balance_cv"]


def _run(cfg_path, mode, seeds, overrides, requested_device="auto"):

    import torch
    from envs.mec_dag_env import MecDagEnv
    from models.policies import build_policy
    from coordinators.intention_arbitration import build_coordinator
    from coordinators.learned_arbitration import build_learned_coordinator
    from algorithms.trainer import TrainConfig, train
    from algorithms.ppo import PPOConfig
    from utils.runtime import configure_torch

    rows = []
    for s in seeds:
        cfg = load_config(cfg_path)
        cfg["seed"] = s
        device = configure_torch(torch, cfg, requested_device)
        set_global_seed(s)
        torch.manual_seed(s)
        env = MecDagEnv(cfg, seed=s)
        env.reset()
        policy = build_policy("gat_ppo", env, cfg)
        if mode == "heuristic":
            policy = build_coordinator(policy, cfg, seed=s)
        elif mode == "learned":
            policy = build_learned_coordinator(policy, cfg, seed=s)
        tcfg = TrainConfig.from_cfg(cfg, **overrides)
        out = train(env, policy, cfg, tcfg=tcfg,
                    ppo_cfg=PPOConfig.from_cfg(cfg), device=device)
        ev = out["eval"]
        rows.append([ev.get(k, 0.0) for k in KEYS])
    return np.asarray(rows)


def _print(name, arr):
    mean, std = arr.mean(0), arr.std(0)
    cells = "".join(f"{m:>14.3f} ±{sd:>6.3f}" for m, sd in zip(mean, std))
    print(f"{name:<16}{cells}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/conflict.yaml")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--rollout-episodes", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=0,
                    help="fixed eval interval; 0 keeps old iters//5 behaviour")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    eval_every = args.eval_every if args.eval_every > 0 else max(1, args.iters // 5)
    overrides = dict(total_iters=args.iters,
                     rollout_episodes=args.rollout_episodes,
                     eval_every=eval_every)

    print("metric order:", KEYS, "\n")
    header = f"{'policy':<16}" + "".join(f"{k[:12]:>21}" for k in KEYS)
    print(header)
    print("-" * len(header))
    base = _run(args.config, "none", args.seeds, overrides, args.device)
    _print("gat_ppo", base)
    heur = _run(args.config, "heuristic", args.seeds, overrides, args.device)
    _print("heuristic_ia", heur)
    learned = _run(args.config, "learned", args.seeds, overrides, args.device)
    _print("learned_ia", learned)

    print("\n>> IA deltas vs bare GAT-PPO (negative = better for cost metrics):")
    for name, arr in (("heuristic", heur), ("learned", learned)):
        print(f"  [{name}]")
        for k, d in zip(KEYS, arr.mean(0) - base.mean(0)):
            print(f"   delta {k:<26} {d:+.4f}")


if __name__ == "__main__":
    main()
