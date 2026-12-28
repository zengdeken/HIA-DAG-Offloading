"""Held-out evaluator for adapted strong baselines.

Uses the host MecDagEnv and its episode_metrics directly.  Results are written
per episode (JSONL) plus a run summary JSON so scenario-level paired analysis is
possible without treating scenarios as independent training replicates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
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


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_checkpoint(path: Path, device):
    import torch
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def _numeric_episode_metrics(metrics: dict) -> dict:
    out = {}
    for key, value in metrics.items():
        if isinstance(value, (bool, int, float, np.integer, np.floating)):
            v = float(value)
            if np.isfinite(v):
                out[key] = v
    return out


def _summarize(records: list[dict], metric_keys: list[str]) -> dict:
    summary = {}
    for key in metric_keys:
        values = np.asarray([r[key] for r in records if key in r], dtype=np.float64)
        if values.size:
            summary[key] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=0)),
                "min": float(values.min()),
                "max": float(values.max()),
                "n": int(values.size),
            }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default="s2s_drl", choices=["s2s_drl"])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="configs/conflict_stress_cost_stable.yaml")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--test-seed", type=int, default=2_000_003)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--output-dir", default="outputs/strong_baselines_v1/s2s_drl/eval_main"
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    import torch

    from baselines.strong.s2s_drl import build_s2s_policy
    from envs.featurizer import Featurizer
    from envs.mec_dag_env import MecDagEnv
    from utils.runtime import configure_torch
    from utils.seed import set_global_seed

    checkpoint_path = Path(args.checkpoint).resolve()
    config_path = (ROOT / args.config).resolve() if not Path(args.config).is_absolute() else Path(args.config)
    cfg = load_config(str(config_path))

    # Device selection follows the host project's runtime configuration.
    device = configure_torch(torch, cfg, args.device)
    ckpt = _load_checkpoint(checkpoint_path, device)
    ckpt_cfg = ckpt.get("config", {})
    baseline_meta = ckpt_cfg.get("strong_baseline", {})
    if baseline_meta.get("name") not in (None, "s2s_drl"):
        raise ValueError(f"Checkpoint baseline metadata is {baseline_meta!r}, expected s2s_drl")

    # Architecture is restored from checkpoint metadata, while the evaluation
    # environment remains the explicitly supplied frozen benchmark config.
    if baseline_meta:
        cfg["strong_baseline"] = baseline_meta

    train_seed = int(ckpt_cfg.get("seed", -1))
    iteration = int(ckpt.get("iteration", 0))

    set_global_seed(args.test_seed)
    torch.manual_seed(args.test_seed)
    env = MecDagEnv(cfg, seed=int(args.test_seed))
    env.reset()
    featurizer = Featurizer(cfg)
    policy = build_s2s_policy(env, cfg).to_device(device)
    policy.load_state_dict(ckpt["policy_state_dict"], strict=True)
    policy.eval()

    if hasattr(env, "_episode_count"):
        env._episode_count = 0

    records = []
    all_metric_keys = set()
    with torch.no_grad():
        for episode in range(int(args.episodes)):
            env.reset()
            done = False
            info = {}
            projected_tasks = 0
            intended_tasks = 0
            decision_epochs = 0

            while not done:
                obs = featurizer(env)
                actions = policy.act_greedy(obs)
                intended_tasks += len(actions)
                decision_epochs += 1
                _, _, _, done, info = env.step(actions)
                projected_tasks += int(info.get("projected_count", 0))

            metrics = _numeric_episode_metrics(info.get("episode_metrics", {}))
            metrics.update(
                projected_tasks=float(projected_tasks),
                projection_task_rate=float(projected_tasks / max(intended_tasks, 1)),
                decision_epochs=float(decision_epochs),
                scheduled_tasks=float(intended_tasks),
            )
            all_metric_keys.update(metrics.keys())
            records.append({
                "kind": "episode",
                "baseline": "s2s_drl",
                "train_seed": train_seed,
                "checkpoint_iteration": iteration,
                "test_seed": int(args.test_seed),
                "episode": int(episode),
                **metrics,
            })

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = (
        f"s2s_drl_trainseed{train_seed}_iter{iteration:04d}_"
        f"testseed{int(args.test_seed)}_n{int(args.episodes)}"
    )
    jsonl_path = output_dir / f"{stem}.jsonl"
    summary_path = output_dir / f"{stem}_summary.json"
    if not args.overwrite and (jsonl_path.exists() or summary_path.exists()):
        raise FileExistsError(
            f"Refusing to overwrite {jsonl_path} / {summary_path}; use a new "
            "--output-dir or pass --overwrite explicitly."
        )

    with jsonl_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

    metric_keys = sorted(all_metric_keys)
    summary = {
        "baseline": "s2s_drl",
        "train_seed": train_seed,
        "checkpoint_iteration": iteration,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "config": str(config_path),
        "config_sha256": _sha256(config_path),
        "test_seed": int(args.test_seed),
        "episodes": int(args.episodes),
        "device": str(device),
        "metrics": _summarize(records, metric_keys),
        "statistics_note": (
            "Per-run mean/std summarize held-out scenarios. Paper-level "
            "significance should use independent training seeds as the primary "
            "replication unit."
        ),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("== strong-baseline evaluation complete ==")
    print("baseline:      s2s_drl")
    print(f"train seed:    {train_seed}")
    print(f"checkpoint:    iter {iteration}")
    print(f"test seed:     {args.test_seed}")
    print(f"episodes:      {args.episodes}")
    print(f"device:        {device}")
    preferred = [
        "weighted_cost", "avg_completion_time", "deadline_violation_ratio",
        "total_energy", "makespan", "completion_p90", "projected_tasks",
        "projection_task_rate",
    ]
    for key in preferred:
        stat = summary["metrics"].get(key)
        if stat:
            print(f"{key:<28} {stat['mean']:.6f} ± {stat['std']:.6f}")
    print(f"episodes JSONL: {jsonl_path}")
    print(f"summary JSON:   {summary_path}")


if __name__ == "__main__":
    main()
