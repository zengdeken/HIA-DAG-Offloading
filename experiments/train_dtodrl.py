"""Train the DTODRL strong baseline (Cao et al., IEEE IoT-J 2024).

Two stages, following the paper:
  1. Unsupervised GAT encoder pre-training (Algorithm 1) on DAGs sampled from
     the training distribution.
  2. PPO on the two-head (node / location) policy, same budget as every other
     learned baseline.

Usage (server):
    python experiments/train_dtodrl.py --seed 0 --iters 300 \
        --rollout-episodes 16 --device cuda
"""
from __future__ import annotations

import argparse
import json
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


class _EftRewardEnv:
    """Env proxy that replaces the reward with paper Eq.22's EFT reduction.

    Only ``step``/``reset`` are intercepted; every other attribute is delegated,
    so the trainer and featurizer see the original environment unchanged.  This
    keeps phase4-revised's source untouched.
    """

    def __init__(self, env):
        self._env = env
        self._prev_est = None

    def __getattr__(self, name):
        return getattr(self._env, name)

    def reset(self, *a, **kw):
        out = self._env.reset(*a, **kw)
        self._prev_est = None
        return out

    def step(self, actions):
        obs, _reward, delta, done, info = self._env.step(actions)
        from baselines.strong.dtodrl import eft_reduction_reward
        r, self._prev_est = eft_reduction_reward(self._env, self._prev_est)
        return obs, r, delta, done, info


def _collect_pretrain_graphs(cfg, featurizer, n_graphs: int, seed: int):
    """Sample DAG graphs from the training distribution for Algorithm 1."""
    import torch
    from envs.mec_dag_env import MecDagEnv

    graphs = []
    env = MecDagEnv(cfg, seed=seed)
    for i in range(n_graphs):
        env._episode_count = i
        env.reset()
        obs = featurizer(env)
        x = torch.as_tensor(obs.node_feat, dtype=torch.float32)
        n = x.size(0)
        adj = torch.zeros((n, n), dtype=torch.bool)
        adj.fill_diagonal_(True)
        if obs.edge_index.shape[1]:
            dst = torch.as_tensor(obs.edge_index[0])
            src = torch.as_tensor(obs.edge_index[1])
            ef = torch.as_tensor(obs.edge_feat)
            forward = ef[:, 1] > 0.5 if ef.size(1) >= 2 else \
                torch.ones(len(src), dtype=torch.bool)
            adj[src[forward], dst[forward]] = True
        graphs.append((x, adj))
    return graphs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/conflict_stress_cost_stable.yaml")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--iters", type=int, default=300)
    p.add_argument("--rollout-episodes", type=int, default=16)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--checkpoint-every", type=int, default=25)
    p.add_argument("--device", default="auto")

    # Stage 1: GAT pre-training (paper Algorithm 1 / Table II).
    p.add_argument("--pretrain-graphs", type=int, default=200)
    p.add_argument("--pretrain-epochs", type=int, default=50)
    p.add_argument("--pretrain-lr", type=float, default=1e-3)
    p.add_argument("--skip-pretrain", action="store_true")

    p.add_argument("--reward", choices=["cost", "eft"], default="cost",
                   help="cost = benchmark weighted cost (comparable to other "
                        "baselines); eft = paper Eq.22 EFT-reduction reward")
    p.add_argument("--output-root", default="outputs/strong_baselines_v1/dtodrl")
    p.add_argument("--resume", default=None)
    args = p.parse_args()

    import numpy as np
    import torch

    from algorithms.ppo import PPOConfig
    from algorithms.trainer import TrainConfig, train
    from baselines.strong.dtodrl import build_dtodrl_policy
    from envs.featurizer import Featurizer
    from envs.mec_dag_env import MecDagEnv
    from utils.config_loader import load_config
    from utils.logger import JsonlLogger
    from utils.runtime import configure_torch
    from utils.seed import set_global_seed

    cfg = load_config(args.config)
    cfg["seed"] = args.seed
    # Table II specifies gamma=0.99 and GAE lambda=0.97; the host config uses
    # 0.995 / 0.95.  Set the paper values for this baseline only.
    cfg.setdefault("rl", {})
    cfg["rl"]["gamma"] = 0.99
    cfg["rl"]["gae_lambda"] = 0.97
    device = configure_torch(torch, cfg, args.device)
    set_global_seed(args.seed)
    torch.manual_seed(args.seed)

    tag = "" if args.reward == "cost" else f"_{args.reward}reward"
    out_root = Path(args.output_root) / f"seed{args.seed}{tag}"
    if out_root.exists() and not args.resume:
        raise SystemExit(
            f"error: {out_root} already exists; use a new --output-root or --resume")
    out_root.mkdir(parents=True, exist_ok=True)

    featurizer = Featurizer(cfg)
    env = MecDagEnv(cfg, seed=args.seed)
    env.reset()
    policy = build_dtodrl_policy(env, cfg)
    policy.to_device(device)

    # ---- Stage 1: unsupervised GAT pre-training ---------------------
    pretrain_meta = {"skipped": bool(args.skip_pretrain)}
    if not args.skip_pretrain:
        print(f"[stage 1] pre-training GAT on {args.pretrain_graphs} graphs "
              f"for {args.pretrain_epochs} epochs", flush=True)
        graphs = _collect_pretrain_graphs(cfg, featurizer, args.pretrain_graphs,
                                          args.seed)
        hist = policy.pretrain_encoder(graphs, epochs=args.pretrain_epochs,
                                       lr=args.pretrain_lr, verbose=True)
        pretrain_meta.update({"graphs": args.pretrain_graphs,
                              "epochs": args.pretrain_epochs,
                              "loss_first": hist[0] if hist else None,
                              "loss_last": hist[-1] if hist else None})
        torch.save({"encoder": policy.encoder.state_dict(),
                    "history": hist, "meta": pretrain_meta},
                   out_root / "gat_encoder_pretrained.pt")
        print(f"[stage 1] loss {hist[0]:.4f} -> {hist[-1]:.4f}", flush=True)
    (out_root / "pretrain_meta.json").write_text(
        json.dumps(pretrain_meta, indent=2), encoding="utf-8")

    # ---- Stage 2: PPO on the two-head policy ------------------------
    train_cfg = TrainConfig.from_cfg(
        cfg, total_iters=args.iters,
        rollout_episodes=args.rollout_episodes,
        eval_every=args.eval_every,
        eval_episodes=args.eval_episodes,
        checkpoint_every=args.checkpoint_every)
    # ---- Table II hyperparameters ------------------------------------
    # The host config anneals 2e-4 -> 2e-5 over 64 iterations.  DTODRL's paper
    # specifies a constant 3e-4 PPO learning rate, gamma 0.99, clip 0.2 and
    # entropy coefficient 0.01, so those values override the host schedule for
    # this baseline only.  The interaction budget is unchanged.
    ppo_cfg = PPOConfig.from_cfg(
        cfg,
        lr=3e-4,
        lr_end=None,          # constant, per Table II
        ent_coef=0.01,
        ent_coef_end=None,    # constant, per Table II
        clip=0.2,
        vf_coef=0.5,
    )
    print(f"[stage 2] PPO lr={ppo_cfg.lr} (constant), ent={ppo_cfg.ent_coef} "
          f"(constant), clip={ppo_cfg.clip}; Table II values", flush=True)

    run_name = f"dtodrl_seed{args.seed}"
    logger = JsonlLogger(str(out_root / "logs"), run_name)
    ckpt_dir = out_root / "checkpoints"
    print(f"[stage 2] PPO iters={args.iters} rollouts={args.rollout_episodes} "
          f"device={device}", flush=True)

    train_env = _EftRewardEnv(env) if args.reward == "eft" else env
    if args.reward == "eft":
        print("[stage 2] reward = paper Eq.22 EFT reduction", flush=True)
    out = train(train_env, policy, cfg, tcfg=train_cfg, ppo_cfg=ppo_cfg,
                device=device, logger=logger,
                checkpoint_dir=str(ckpt_dir), run_name=run_name,
                resume_path=args.resume)

    summary = {
        "algorithm": "dtodrl",
        "seed": args.seed,
        "iters": args.iters,
        "rollout_episodes": args.rollout_episodes,
        "best_cost": out.get("best_cost"),
        "best_eval": out.get("best_eval", {}),
        "last_eval": out.get("last_eval", {}),
        "reward": args.reward,
        "pretrain": pretrain_meta,
    }
    (out_root / "final_summary.json").write_text(
        json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print(f"\n== DTODRL seed{args.seed} ==\n"
          f"   best_cost={out.get('best_cost')}\n"
          f"   best_eval={json.dumps(out.get('best_eval', {}), default=float)}",
          flush=True)


if __name__ == "__main__":
    main()
