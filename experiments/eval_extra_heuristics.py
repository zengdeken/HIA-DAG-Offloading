"""Frozen-protocol evaluation for the additional scheduling heuristics.

Emits the same per-episode JSONL and summary JSON format as
``experiments/evaluate_rule_paper.py`` so the results can be dropped into the
paper's main table without format conversion.
"""
from __future__ import annotations

import argparse
import json
import math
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


def _stats(values):
    import numpy as np

    arr = np.asarray(list(values), dtype=float)
    n = len(arr)
    mean = float(arr.mean()) if n else 0.0
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    half = 1.96 * sd / math.sqrt(n) if n > 1 else 0.0
    return {"n": n, "mean": mean, "sd": sd,
            "ci95_low": mean - half, "ci95_high": mean + half}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/conflict_stress_cost_stable.yaml")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--test-seed", type=int, default=2_000_003)
    p.add_argument("--output-dir", default="outputs/paper_eval_extra_heuristics")
    p.add_argument("--only", nargs="+", default=None,
                   help="restrict to these policy names")
    args = p.parse_args()

    from baselines import SCHEDULING_POLICIES, run_episode
    from envs.mec_dag_env import MecDagEnv
    from utils.config_loader import load_config
    from utils.seed import set_global_seed

    eval_cfg = load_config(args.config)
    eval_cfg["seed"] = int(args.test_seed)
    set_global_seed(args.test_seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    selected = SCHEDULING_POLICIES
    if args.only:
        wanted = {name.lower() for name in args.only}
        selected = [c for c in SCHEDULING_POLICIES if c.name in wanted]

    for policy_cls in selected:
        policy = policy_cls()
        env = MecDagEnv(eval_cfg, seed=args.test_seed)
        env._episode_count = 0
        rows = []
        for ep in range(args.episodes):
            env.reset()
            metrics, _ = run_episode(env, policy)
            rows.append({"episode": ep,
                         "scenario_seed": int(env.seed + 10_000 * ep),
                         **{k: float(metrics.get(k, 0.0)) for k in BASE_METRICS}})
        summary = {k: _stats(r[k] for r in rows) for k in BASE_METRICS}
        stem = f"{policy.name}_testseed{args.test_seed}_n{args.episodes}"
        (out_dir / f"{stem}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        (out_dir / f"{stem}_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8")
        print(f"{policy.name:>8s} cost={summary['weighted_cost']['mean']:.4f}"
              f" +/-{summary['weighted_cost']['sd']:.4f}"
              f" makespan={summary['makespan']['mean']:.3f}"
              f" dvr={summary['deadline_violation_ratio']['mean']:.3f}"
              f" energy={summary['total_energy']['mean']:.2f}", flush=True)


if __name__ == "__main__":
    main()
