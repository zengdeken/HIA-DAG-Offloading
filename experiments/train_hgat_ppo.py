"""Reconstructed HGAT-PPO trainer (the original script was lost; rebuilt
2026-12-23 from the frozen contract).

Rebuilt to match exactly the interface consumed by
``experiments/evaluate_hgat_ppo.py``:
- policy built via ``baselines.strong.hgat_ppo.build_hgat_policy(env, cfg)``
- trained by the shared ``algorithms.trainer.train`` loop (same budget
  conventions as the other ``train.py`` baselines)
- checkpoints carry ``config.strong_baseline.name == "hgat_ppo"`` so the
  evaluator's metadata check passes; naming ``hgat_ppo_seed{seed}_iter####.pt``
  matches the surviving diamond checkpoints in outputs/hgat_ppo_repro/ckpt.

Usage (repo root):
    python experiments/train_hgat_ppo.py --config configs/<cfg>.yaml \
        --seed 0 --iters 300 --device cuda \
        --log-dir outputs/<root>/logs --checkpoint-dir outputs/<root>/ckpt
"""
import argparse
import sys
from pathlib import Path


def _project_root() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in [here, *here.parents]:
        if (candidate / "algorithms").is_dir() and (candidate / "configs").is_dir():
            return candidate
    raise RuntimeError("Could not locate the MEC-DAG project root.")


ROOT = _project_root()
sys.path.insert(0, str(ROOT))

from utils.config_loader import load_config
from utils.logger import JsonlLogger
from utils.seed import set_global_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/conflict_stress_cost_stable.yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--iters", type=int, default=None)
    parser.add_argument("--rollout-episodes", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--eval-episodes", type=int, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--log-dir", default="outputs/logs")
    parser.add_argument("--checkpoint-dir", default="outputs/checkpoints")
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()

    import torch

    from algorithms.ppo import PPOConfig
    from algorithms.trainer import TrainConfig, train
    from baselines.strong.hgat_ppo import build_hgat_policy
    from envs.mec_dag_env import MecDagEnv
    from utils.runtime import configure_torch

    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    # evaluator metadata contract (evaluate_hgat_ppo.py reads this)
    cfg.setdefault("strong_baseline", {}).setdefault("name", "hgat_ppo")

    device = configure_torch(torch, cfg, args.device)
    set_global_seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])

    env = MecDagEnv(cfg, seed=cfg["seed"])
    env.reset()
    policy = build_hgat_policy(env, cfg)
    run_name = f"hgat_ppo_seed{cfg['seed']}"

    overrides = {}
    for argument_name, config_name in [
        ("iters", "total_iters"),
        ("rollout_episodes", "rollout_episodes"),
        ("eval_every", "eval_every"),
        ("eval_episodes", "eval_episodes"),
        ("checkpoint_every", "checkpoint_every"),
    ]:
        value = getattr(args, argument_name)
        if value is not None:
            overrides[config_name] = value

    train_cfg = TrainConfig.from_cfg(cfg, **overrides)
    logger = JsonlLogger(args.log_dir, run_name)
    checkpoint_dir = Path(args.checkpoint_dir) / run_name

    print(
        f"== training {run_name} on {args.config} "
        f"(seed={cfg['seed']}, iters={train_cfg.total_iters}, "
        f"device={device}) ==",
        flush=True,
    )
    print(f"log: {logger.path}", flush=True)
    print(f"checkpoints: {checkpoint_dir}", flush=True)
    print(f"policy params: {sum(p.numel() for p in policy.parameters()):,}")

    output = train(
        env,
        policy,
        cfg,
        tcfg=train_cfg,
        ppo_cfg=PPOConfig.from_cfg(cfg),
        device=device,
        logger=logger,
        checkpoint_dir=str(checkpoint_dir),
        run_name=run_name,
        resume_path=args.resume,
    )

    print("\n== best validation eval ==")
    for key, value in output["best_eval"].items():
        print(f"   {key:<28} {value:.4f}")
    print("\n== last validation eval ==")
    for key, value in output["last_eval"].items():
        print(f"   {key:<28} {value:.4f}")
    print(f"\nlog written to: {logger.path}")
    print(f"checkpoints written to: {checkpoint_dir}")


if __name__ == "__main__":
    main()
