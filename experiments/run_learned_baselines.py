"""Train learned baselines with durable logs and per-seed checkpoints.

This script can be placed either in ``experiments/`` or in the project root.
Each algorithm/seed run writes its own JSONL log and checkpoint files, so a
server shutdown does not erase completed evaluation points.
"""
import argparse
import csv
import os
import sys
from pathlib import Path


def _project_root() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in [here, *here.parents]:
        if (candidate / "algorithms").is_dir() and (candidate / "configs").is_dir():
            return candidate
    raise RuntimeError("Could not locate project root containing algorithms/ and configs/.")


ROOT = _project_root()
sys.path.insert(0, str(ROOT))

import numpy as np

from utils.config_loader import load_config
from utils.logger import JsonlLogger
from utils.seed import set_global_seed


KEYS = [
    "makespan",
    "avg_completion_time",
    "weighted_cost",
    "mean_app_reward",
    "deadline_violation_ratio",
    "edge_load_balance_cv",
]


def _rule_rows(cfg, seeds):
    from baselines import RULE_POLICIES, run_episode
    from envs.mec_dag_env import MecDagEnv

    rows = {}
    for policy_class in RULE_POLICIES:
        values = []
        for seed in seeds:
            env = MecDagEnv(cfg, seed=seed)
            metrics, _ = run_episode(env, policy_class())
            values.append([metrics[key] for key in KEYS])
        rows[policy_class.name] = np.asarray(values)
    return rows


def _learned_rows(cfg_path, algos, seeds, overrides,
                  requested_device="auto", log_dir="outputs/logs",
                  checkpoint_dir="outputs/checkpoints", resume=False,
                  use_best=True):
    import torch

    from algorithms.ppo import PPOConfig
    from algorithms.trainer import TrainConfig, train
    from envs.mec_dag_env import MecDagEnv
    from models.policies import build_policy
    from utils.runtime import configure_torch

    rows = {}
    run_records = []

    for algo in algos:
        values = []
        for seed in seeds:
            cfg = load_config(cfg_path)
            cfg["seed"] = seed
            device = configure_torch(torch, cfg, requested_device)
            set_global_seed(seed)
            torch.manual_seed(seed)

            env = MecDagEnv(cfg, seed=seed)
            env.reset()
            policy = build_policy(algo, env, cfg)
            train_cfg = TrainConfig.from_cfg(cfg, **overrides)
            ppo_cfg = PPOConfig.from_cfg(cfg)

            run_name = f"{algo}_seed{seed}"
            logger = JsonlLogger(log_dir, run_name)
            run_checkpoint_dir = Path(checkpoint_dir) / algo / f"seed{seed}"
            resume_path = run_checkpoint_dir / f"{run_name}_last.pt"
            resolved_resume = (
                str(resume_path) if resume and resume_path.exists() else None
            )

            print(
                f"\n== {run_name}: iters={train_cfg.total_iters}, "
                f"rollouts={train_cfg.rollout_episodes}, "
                f"eval_every={train_cfg.eval_every}, "
                f"eval_episodes={train_cfg.eval_episodes}, "
                f"device={device} ==",
                flush=True,
            )
            print(f"log: {logger.path}", flush=True)
            print(f"checkpoints: {run_checkpoint_dir}", flush=True)

            output = train(
                env,
                policy,
                cfg,
                tcfg=train_cfg,
                ppo_cfg=ppo_cfg,
                device=device,
                logger=logger,
                checkpoint_dir=str(run_checkpoint_dir),
                run_name=run_name,
                resume_path=resolved_resume,
            )

            eval_metrics = (
                output["best_eval"] if use_best else output["last_eval"]
            )
            values.append([eval_metrics.get(key, 0.0) for key in KEYS])
            run_records.append({
                "algo": algo,
                "seed": seed,
                "selected": "best" if use_best else "last",
                "best_cost": output["best_cost"],
                "log_path": logger.path,
                "checkpoint_dir": str(run_checkpoint_dir),
                **{key: eval_metrics.get(key, 0.0) for key in KEYS},
            })

        rows[algo] = np.asarray(values)

    return rows, run_records


def _print_table(rows: dict):
    header = f"{'policy':<14}" + "".join(f"{key:>26}" for key in KEYS)
    print(header)
    print("-" * len(header))
    for name, array in rows.items():
        mean = array.mean(axis=0)
        std = array.std(axis=0)
        cells = "".join(
            f"{m:>16.3f} ±{s:>7.3f}" for m, s in zip(mean, std)
        )
        print(f"{name:<14}{cells}")


def _save_summary(path: str, records: list[dict]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        return
    fieldnames = list(records[0].keys())
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/small.yaml")
    parser.add_argument(
        "--algos",
        nargs="+",
        default=["gat_ppo", "ppo_flat", "mappo"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--iters", type=int, default=None)
    parser.add_argument("--rollout-episodes", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--eval-episodes", type=int, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=None)
    parser.add_argument("--skip-rules", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--log-dir", default="outputs/logs")
    parser.add_argument("--checkpoint-dir", default="outputs/checkpoints")
    parser.add_argument(
        "--summary-csv",
        default="outputs/results/learned_baselines_summary.csv",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume each run from its *_last.pt checkpoint when present",
    )
    parser.add_argument(
        "--use-last",
        action="store_true",
        help="tabulate the last checkpoint instead of best validation point",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    overrides = {}
    if args.iters is not None:
        overrides["total_iters"] = args.iters
    if args.rollout_episodes is not None:
        overrides["rollout_episodes"] = args.rollout_episodes
    if args.eval_every is not None:
        overrides["eval_every"] = args.eval_every
    if args.eval_episodes is not None:
        overrides["eval_episodes"] = args.eval_episodes
    if args.checkpoint_every is not None:
        overrides["checkpoint_every"] = args.checkpoint_every

    rows = {}
    if not args.skip_rules:
        rows.update(_rule_rows(cfg, args.seeds))

    learned_rows, records = _learned_rows(
        args.config,
        args.algos,
        args.seeds,
        overrides,
        requested_device=args.device,
        log_dir=args.log_dir,
        checkpoint_dir=args.checkpoint_dir,
        resume=args.resume,
        use_best=not args.use_last,
    )
    rows.update(learned_rows)

    print()
    _print_table(rows)
    _save_summary(args.summary_csv, records)
    print(f"\nsummary written to: {args.summary_csv}", flush=True)


if __name__ == "__main__":
    main()
