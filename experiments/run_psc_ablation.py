"""Phase-4 ablation: does the GAT-RGD potential + PBRS shaping (PSC) help?

Trains the backbone in three configurations on the conflict scenario and
tabulates greedy-eval metrics over seeds:

    gat_ppo_ia          (Phase 3: arbitration, sparse team reward)
    gat_ppo_ia_psc      (Phase 4: + structural potential + PBRS shaping)

and, for reference, gat_ppo (no IA, no PSC). Because PBRS is policy-invariant
(shaping.pbrs, Theorem 1), PSC should not change the optimum -- the expected
gain is faster / lower-variance credit assignment under the sparse team reward,
i.e. better metrics at a fixed iteration budget.

Usage:
    python experiments/run_psc_ablation.py --config configs/conflict.yaml \
        --iters 200 --seeds 0 1 2
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from utils.config_loader import load_config
from utils.seed import set_global_seed

KEYS = ["makespan", "avg_completion_time", "weighted_cost",
        "mean_app_reward", "deadline_violation_ratio", "edge_load_balance_cv"]


def _run(cfg_path, use_ia, use_psc, seeds, overrides, device="cpu"):
    import torch
    from envs.mec_dag_env import MecDagEnv
    from models.policies import build_policy
    from models.potential import build_potential
    from coordinators.intention_arbitration import build_coordinator
    from algorithms.trainer import TrainConfig
    from algorithms.ppo import PPOConfig
    from algorithms.psc import PSCConfig
    from algorithms.psc_trainer import train_psc
    from utils.runtime import configure_torch

    rows = []
    for s in seeds:
        cfg = load_config(cfg_path)
        cfg["seed"] = s
        resolved_device = configure_torch(torch, cfg, device)
        set_global_seed(s)
        torch.manual_seed(s)
        env = MecDagEnv(cfg, seed=s)
        env.reset()
        policy = build_policy("gat_ppo", env, cfg)
        if use_ia:
            policy = build_coordinator(policy, cfg, seed=s)
        potential = build_potential(cfg)
        psc_cfg = PSCConfig.from_cfg(cfg, enabled=use_psc)
        tcfg = TrainConfig.from_cfg(cfg, **overrides)
        out = train_psc(env, policy, potential, cfg, tcfg=tcfg,
                        ppo_cfg=PPOConfig.from_cfg(cfg), psc_cfg=psc_cfg, device=resolved_device)
        rows.append([out["eval"].get(k, 0.0) for k in KEYS])
    return np.asarray(rows)


def _print(name, arr):
    mean, std = arr.mean(0), arr.std(0)
    cells = "".join(f"{m:>13.3f} ±{sd:>6.3f}" for m, sd in zip(mean, std))
    print(f"{name:<18}{cells}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/conflict.yaml")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--rollout-episodes", type=int, default=8)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    overrides = dict(total_iters=args.iters,
                     rollout_episodes=args.rollout_episodes,
                     eval_every=max(1, args.iters // 5))

    print("metric order:", KEYS, "\n")
    header = f"{'policy':<18}" + "".join(f"{k[:11]:>20}" for k in KEYS)
    print(header)
    print("-" * len(header))
    base = _run(args.config, False, False, args.seeds, overrides, args.device)
    _print("gat_ppo", base)
    ia = _run(args.config, True, False, args.seeds, overrides, args.device)
    _print("gat_ppo_ia", ia)
    psc = _run(args.config, True, True, args.seeds, overrides, args.device)
    _print("gat_ppo_ia_psc", psc)

    print("\n>> PSC effect over IA (negative = better on cost-like metrics):")
    delta = psc.mean(0) - ia.mean(0)
    for k, d in zip(KEYS, delta):
        print(f"   delta {k:<26} {d:+.4f}")


if __name__ == "__main__":
    main()
