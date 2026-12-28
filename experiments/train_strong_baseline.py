"""Train strong learned baselines without modifying the host training code."""
from __future__ import annotations

import argparse
import hashlib
import json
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


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default="s2s_drl", choices=["s2s_drl"])
    parser.add_argument("--config", default="configs/conflict_stress_cost_stable.yaml")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iters", type=int, default=None)
    parser.add_argument("--rollout-episodes", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--eval-episodes", type=int, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--output-root", default="outputs/strong_baselines_v1/s2s_drl"
    )
    parser.add_argument("--resume", default=None)

    # Method-specific architecture. Defaults are frozen for the main baseline.
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--decoder-layers", type=int, default=2)
    parser.add_argument("--action-embed-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.0)
    args = parser.parse_args()

    import torch

    from algorithms.ppo import PPOConfig
    from algorithms.trainer import TrainConfig, train
    from baselines.strong.s2s_drl import build_s2s_policy
    from envs.mec_dag_env import MecDagEnv
    from utils.runtime import configure_torch

    config_path = (ROOT / args.config).resolve() if not Path(args.config).is_absolute() else Path(args.config)
    cfg = load_config(str(config_path))
    cfg["seed"] = int(args.seed)
    cfg["strong_baseline"] = {
        "name": "s2s_drl",
        "adaptation": "unified_mec_dag_benchmark",
        "s2s_drl": {
            "hidden": int(args.hidden),
            "decoder_layers": int(args.decoder_layers),
            "action_embed_dim": int(args.action_embed_dim),
            "dropout": float(args.dropout),
            "bidirectional_encoder": True,
            "attention": "luong_style",
            "fixed_action_vocabulary": True,
        },
    }

    device = configure_torch(torch, cfg, args.device)
    set_global_seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])

    env = MecDagEnv(cfg, seed=cfg["seed"])
    env.reset()
    policy = build_s2s_policy(env, cfg)

    run_name = f"s2s_drl_seed{cfg['seed']}"
    output_root = Path(args.output_root)
    log_dir = output_root / "logs"
    checkpoint_dir = output_root / "checkpoints" / run_name
    manifest_dir = output_root / "manifests"

    if args.resume is None and checkpoint_dir.exists() and any(checkpoint_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite existing checkpoints in {checkpoint_dir}. "
            "Use a new --output-root or pass --resume explicitly."
        )

    overrides = {}
    for arg_name, cfg_name in [
        ("iters", "total_iters"),
        ("rollout_episodes", "rollout_episodes"),
        ("eval_every", "eval_every"),
        ("eval_episodes", "eval_episodes"),
        ("checkpoint_every", "checkpoint_every"),
    ]:
        value = getattr(args, arg_name)
        if value is not None:
            overrides[cfg_name] = value

    train_cfg = TrainConfig.from_cfg(cfg, **overrides)
    ppo_cfg = PPOConfig.from_cfg(cfg)
    logger = JsonlLogger(str(log_dir), run_name)

    manifest_dir.mkdir(parents=True, exist_ok=True)
    baseline_source = ROOT / "baselines" / "strong" / "s2s_drl.py"
    manifest = {
        "baseline": "S2S-DRL-MEC",
        "run_name": run_name,
        "seed": int(cfg["seed"]),
        "config_path": str(config_path),
        "config_sha256": _sha256(config_path),
        "baseline_source_sha256": _sha256(baseline_source),
        "train_budget": {
            "iterations": int(train_cfg.total_iters),
            "rollout_episodes_per_iteration": int(train_cfg.rollout_episodes),
            "validation_every": int(train_cfg.eval_every),
            "validation_episodes": int(train_cfg.eval_episodes),
        },
        "ppo": vars(ppo_cfg),
        "architecture": cfg["strong_baseline"]["s2s_drl"],
        "fairness": {
            "host_environment": True,
            "host_reward": True,
            "host_action_mask": True,
            "host_smdp_gae": True,
            "host_ppo_update": True,
            "same_validation_protocol": True,
        },
    }
    manifest_path = manifest_dir / f"{run_name}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(
        f"== training {run_name} on {config_path} "
        f"(seed={cfg['seed']}, iters={train_cfg.total_iters}, device={device}) ==",
        flush=True,
    )
    print(f"log: {logger.path}", flush=True)
    print(f"checkpoints: {checkpoint_dir}", flush=True)
    print(f"manifest: {manifest_path}", flush=True)
    print(f"policy params: {sum(p.numel() for p in policy.parameters()):,}")

    output = train(
        env, policy, cfg,
        tcfg=train_cfg,
        ppo_cfg=ppo_cfg,
        device=device,
        logger=logger,
        checkpoint_dir=str(checkpoint_dir),
        run_name=run_name,
        resume_path=args.resume,
    )

    print("\n== best validation eval ==")
    for key, value in output["best_eval"].items():
        print(f"   {key:<28} {value:.6f}")
    print("\n== last validation eval ==")
    for key, value in output["last_eval"].items():
        print(f"   {key:<28} {value:.6f}")


if __name__ == "__main__":
    main()
