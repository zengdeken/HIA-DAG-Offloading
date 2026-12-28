"""Train QMIX / COMA with the shared PPO trainer under the frozen protocol.

Usage (on the server, from the phase4-revised root):
    python experiments/train_credit_baselines.py --algos qmix coma \
        --seeds 0 1 2 3 4 --iters 300 --rollout-episodes 16 --device cuda
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _project_root() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in [here, *here.parents]:
        if (candidate / "algorithms").is_dir() and (candidate / "configs").is_dir():
            return candidate
    raise RuntimeError("Could not locate the project root.")


ROOT = _project_root()
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algos", nargs="+", default=["qmix", "coma"])
    p.add_argument("--config", default="configs/conflict_stress_cost_stable.yaml")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--iters", type=int, default=300)
    p.add_argument("--rollout-episodes", type=int, default=16)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--checkpoint-every", type=int, default=25)
    p.add_argument("--device", default="auto")
    p.add_argument("--log-dir", default="outputs/logs_credit")
    p.add_argument("--checkpoint-dir", default="outputs/checkpoints_credit")
    args = p.parse_args()

    import numpy as np
    import torch

    from algorithms.ppo import PPOConfig
    from algorithms.trainer import TrainConfig, train
    from envs.featurizer import Featurizer
    from envs.mec_dag_env import MecDagEnv
    from models.strong_credit_assignment import ComaPolicy, QmixPolicy
    from utils.config_loader import load_config
    from utils.logger import JsonlLogger
    from utils.runtime import configure_torch
    from utils.seed import set_global_seed

    builders = {"qmix": QmixPolicy, "coma": ComaPolicy}
    records = []

    for algo in args.algos:
        for seed in args.seeds:
            cfg = load_config(args.config)
            cfg["seed"] = seed
            device = configure_torch(torch, cfg, args.device)
            set_global_seed(seed)
            torch.manual_seed(seed)

            env = MecDagEnv(cfg, seed=seed)
            obs = env.reset()
            policy = builders[algo]()
            featurizer = Featurizer(cfg)
            glb_dim = featurizer(env).global_feat.shape[0]
            policy._build(env.n_actions, glb_dim)
            policy.to_device(device)

            train_cfg = TrainConfig.from_cfg(
                cfg, total_iters=args.iters,
                rollout_episodes=args.rollout_episodes,
                eval_every=args.eval_every,
                eval_episodes=args.eval_episodes,
                checkpoint_every=args.checkpoint_every)
            ppo_cfg = PPOConfig.from_cfg(cfg)

            run_name = f"{algo}_seed{seed}"
            logger = JsonlLogger(args.log_dir, run_name)
            ckpt_dir = Path(args.checkpoint_dir) / algo / f"seed{seed}"
            print(f"\n== {run_name} iters={args.iters} device={device} ==", flush=True)

            out = train(env, policy, cfg, tcfg=train_cfg, ppo_cfg=ppo_cfg,
                        device=device, logger=logger,
                        checkpoint_dir=str(ckpt_dir), run_name=run_name,
                        resume_path=None)
            ev = out["best_eval"]
            records.append({"algo": algo, "seed": seed,
                            "cost": ev.get("weighted_cost", float("nan")),
                            "makespan": ev.get("makespan", float("nan")),
                            "dvr": ev.get("deadline_violation_ratio", float("nan"))})
            print(f"   {algo} seed{seed}: cost={records[-1]['cost']:.4f}", flush=True)

    print("\n== summary ==")
    for algo in args.algos:
        vals = np.asarray([r["cost"] for r in records if r["algo"] == algo])
        if vals.size:
            print(f"{algo:>6s} mean={vals.mean():.4f} sd={vals.std(ddof=1) if vals.size>1 else 0:.4f} n={vals.size}")


if __name__ == "__main__":
    main()
