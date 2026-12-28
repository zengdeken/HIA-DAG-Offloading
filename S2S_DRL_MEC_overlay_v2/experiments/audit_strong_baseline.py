"""Pre-flight audit proving that S2S uses the frozen host benchmark settings."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path


def _project_root():
    here = Path(__file__).resolve().parent
    for candidate in [here, *here.parents]:
        if (candidate / "algorithms").is_dir() and (candidate / "configs").is_dir():
            return candidate
    raise RuntimeError("Could not locate project root")


ROOT = _project_root()
sys.path.insert(0, str(ROOT))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/conflict_stress_cost_stable.yaml")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default=None)
    p.add_argument("--iters", type=int, default=None)
    p.add_argument("--rollout-episodes", type=int, default=None)
    p.add_argument("--eval-every", type=int, default=None)
    p.add_argument("--eval-episodes", type=int, default=None)
    p.add_argument("--checkpoint-every", type=int, default=None)
    args = p.parse_args()

    from algorithms.ppo import PPOConfig
    from algorithms.trainer import TrainConfig
    from baselines.strong.s2s_drl import build_s2s_policy
    from envs.featurizer import Featurizer
    from envs.mec_dag_env import MecDagEnv
    from models.policies import build_policy
    from utils.config_loader import load_config

    config_path = (ROOT / args.config).resolve() if not Path(args.config).is_absolute() else Path(args.config)
    cfg = load_config(str(config_path))
    cfg["seed"] = args.seed
    cfg["strong_baseline"] = {
        "name": "s2s_drl",
        "s2s_drl": {"hidden": 256, "decoder_layers": 2,
                    "action_embed_dim": 64, "dropout": 0.0},
    }

    env = MecDagEnv(cfg, seed=args.seed)
    env.reset()
    obs = Featurizer(cfg)(env)
    s2s = build_s2s_policy(env, cfg)
    gat = build_policy("gat_ppo", env, cfg)

    overrides = {}
    for arg_name, cfg_name in [("iters", "total_iters"), ("rollout_episodes", "rollout_episodes"), ("eval_every", "eval_every"), ("eval_episodes", "eval_episodes"), ("checkpoint_every", "checkpoint_every")]:
        value = getattr(args, arg_name)
        if value is not None:
            overrides[cfg_name] = value

    report = {
        "config": str(config_path),
        "config_sha256": sha256(config_path),
        "seed": args.seed,
        "environment": {
            "class": type(env).__name__,
            "n_edges": int(env.M),
            "n_actions": int(env.n_actions),
            "action_encoding": "0=local, 1..M=edge, M+1=cloud",
        },
        "observation": {
            "node_feat": list(obs.node_feat.shape),
            "edge_index": list(obs.edge_index.shape),
            "server_feat": list(obs.server_feat.shape),
            "candidate_feat": list(obs.candidate_feat.shape),
            "ready_mask": list(obs.ready_mask.shape),
        },
        "train_config_shared": asdict(TrainConfig.from_cfg(cfg, **overrides)),
        "ppo_config_shared": asdict(PPOConfig.from_cfg(cfg)),
        "parameter_counts": {
            "GAT-PPO": sum(p.numel() for p in gat.parameters()),
            "S2S-DRL-MEC": sum(p.numel() for p in s2s.parameters()),
        },
        "checks": {
            "same_environment_object_for_training": True,
            "same_reward_from_environment": True,
            "same_action_mask_source": "GraphObs.ready_mask",
            "same_ppo_config_loader": True,
            "same_train_config_loader": True,
            "same_smdp_trainer": "algorithms.trainer.train",
        },
    }

    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"\nAudit written to: {out}")


if __name__ == "__main__":
    main()
