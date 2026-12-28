"""Deterministic held-out evaluator for the HGAT-PPO strong baseline.

Loads a checkpoint produced by ``experiments/train_hgat_ppo.py``, runs the
frozen greedy policy over ``--episodes`` scenarios and writes per-episode JSONL
with the same field names as ``experiments/evaluate_paper.py`` (plus the
metadata record and a summary JSON).  The environment, featurizer and metric
definitions are the host project's, unchanged.

Example
-------
    python experiments/evaluate_hgat_ppo.py \
        --checkpoint outputs/hgat_ppo/checkpoints/hgat_ppo_seed0/hgat_ppo_seed0_last.pt \
        --config configs/conflict_stress_cost_stable.yaml \
        --episodes 200 --out outputs/hgat_ppo/eval
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np


def _project_root() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in [here, *here.parents]:
        if (candidate / "algorithms").is_dir() and (candidate / "configs").is_dir():
            return candidate
    raise RuntimeError("Could not locate the MEC-DAG project root.")


ROOT = _project_root()
sys.path.insert(0, str(ROOT))

from utils.config_loader import load_config

# Same metric sets as experiments/evaluate_paper.py.
BASE_METRICS = [
    "makespan",
    "avg_completion_time",
    "weighted_cost",
    "mean_app_reward",
    "app_cost_std",
    "max_app_cost",
    "completion_p90",
    "deadline_violation_ratio",
    "edge_load_balance_cv",
    "resource_load_balance_cv",
    "cloud_usage_ratio",
    "total_energy",
]

MECH_METRICS = [
    "decision_epochs",
    "ready_task_decisions",
    "projected_tasks",
    "projection_task_rate",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _torch_load(path: Path, device: str):
    import torch
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def _stats(values) -> dict:
    arr = np.asarray(list(values), dtype=float)
    n = len(arr)
    mean = float(arr.mean()) if n else 0.0
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    half = 1.96 * sd / math.sqrt(n) if n > 1 else 0.0
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "ci95_low": mean - half,
        "ci95_high": mean + half,
    }


def _evaluate_episodes(env, policy, featurizer, n_episodes: int):
    rows = []
    env._episode_count = 0

    for ep in range(n_episodes):
        scenario_seed = int(env.seed + 10_000 * ep)
        env.reset()
        done = False
        info = {}

        decision_epochs = 0
        ready_task_decisions = 0
        projected_tasks = 0

        while not done:
            obs = featurizer(env)
            decision_epochs += 1
            ready_task_decisions += len(obs.ready_tids)
            actions = policy.act_greedy(obs)
            _, _, _, done, info = env.step(actions)
            projected_tasks += int(info.get("projected_count", 0))

        m = info.get("episode_metrics", {})
        rows.append({
            "episode": ep,
            "scenario_seed": scenario_seed,
            **{k: float(m.get(k, 0.0)) for k in BASE_METRICS},
            "decision_epochs": int(decision_epochs),
            "ready_task_decisions": int(ready_task_decisions),
            "projected_tasks": int(projected_tasks),
            "projection_task_rate": float(
                projected_tasks / max(ready_task_decisions, 1)),
        })

    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="configs/conflict_stress_cost_stable.yaml")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--test-seed", type=int, default=2_000_003)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", default="outputs/hgat_ppo/eval")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.episodes <= 0:
        raise ValueError("--episodes must be positive.")

    import torch

    from baselines.strong.hgat_ppo import build_hgat_policy
    from envs.featurizer import Featurizer
    from envs.mec_dag_env import MecDagEnv
    from utils.runtime import configure_torch
    from utils.seed import set_global_seed

    checkpoint_path = Path(args.checkpoint).resolve()
    config_path = (ROOT / args.config).resolve() \
        if not Path(args.config).is_absolute() else Path(args.config)
    cfg = load_config(str(config_path))

    device = configure_torch(torch, cfg, args.device)
    ckpt = _torch_load(checkpoint_path, device)
    if "policy_state_dict" not in ckpt:
        raise KeyError("Checkpoint has no policy_state_dict.")

    ckpt_cfg = ckpt.get("config", {}) or {}
    baseline_meta = ckpt_cfg.get("strong_baseline", {})
    if baseline_meta.get("name") not in (None, "hgat_ppo"):
        raise ValueError(
            f"Checkpoint baseline metadata is {baseline_meta!r}, expected hgat_ppo")
    if baseline_meta:
        cfg["strong_baseline"] = baseline_meta

    train_seed = int(ckpt_cfg.get("seed", -1))
    iteration = int(ckpt.get("iteration", 0))

    set_global_seed(args.test_seed)
    torch.manual_seed(args.test_seed)
    env = MecDagEnv(cfg, seed=int(args.test_seed))
    env.reset()
    featurizer = Featurizer(cfg)
    policy = build_hgat_policy(env, cfg).to_device(device)
    policy.load_state_dict(ckpt["policy_state_dict"], strict=True)
    policy.eval()

    rows = _evaluate_episodes(env, policy, featurizer, int(args.episodes))

    summary = {
        key: _stats(row[key] for row in rows)
        for key in BASE_METRICS + MECH_METRICS
    }
    metadata = {
        "method": "hgat_ppo",
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "checkpoint_iteration": iteration,
        "training_seed": train_seed,
        "test_seed": int(args.test_seed),
        "episodes": int(args.episodes),
        "device": str(device),
        "evaluation_config": str(config_path),
        "config_sha256": _sha256(config_path),
        "feature_normalization": "evaluation_config",
        "action_space_note": (
            "Actor head dimension is M+2; the checkpoint is only valid for "
            "env.n_edges of the training config."
        ),
    }

    stem = (
        f"hgat_ppo_trainseed{train_seed}_iter{iteration:04d}_"
        f"testseed{int(args.test_seed)}_n{int(args.episodes)}"
    )
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"{stem}.jsonl"
    summary_path = out_dir / f"{stem}_summary.json"
    if not args.overwrite and (jsonl_path.exists() or summary_path.exists()):
        raise FileExistsError(
            f"Refusing to overwrite {jsonl_path} / {summary_path}; use a new "
            "--out directory or pass --overwrite explicitly.")

    with jsonl_path.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"kind": "metadata", **metadata}) + "\n")
        for row in rows:
            f.write(json.dumps({"kind": "episode", **row}) + "\n")

    with summary_path.open("w", encoding="utf-8") as f:
        json.dump({"metadata": metadata, "summary": summary}, f, indent=2)

    print("== HGAT-PPO evaluation complete ==")
    print("method:       hgat_ppo")
    print(f"train seed:   {train_seed}")
    print(f"checkpoint:   iter {iteration}")
    print(f"test seed:    {args.test_seed}")
    print(f"episodes:     {args.episodes}")
    print(f"device:       {device}")
    for key in [
        "weighted_cost",
        "avg_completion_time",
        "deadline_violation_ratio",
        "total_energy",
        "makespan",
        "completion_p90",
        "projected_tasks",
        "projection_task_rate",
    ]:
        s = summary[key]
        print(f"{key:<28} {s['mean']:.6f} ± {s['sd']:.6f}")
    print(f"episodes JSONL: {jsonl_path}")
    print(f"summary JSON:   {summary_path}")


if __name__ == "__main__":
    main()
