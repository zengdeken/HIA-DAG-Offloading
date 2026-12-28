"""Frozen held-out evaluation for rule baselines (incl. HEFT).

Mirrors experiments/evaluate_paper.py: same 200 held-out scenarios
(test_seed=2000003, scenario_seed = env.seed + 10000*ep), same metric rows and
summary format, so rule baselines and learned methods land in one table.
"""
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

from baselines import RULE_POLICIES, run_episode  # noqa: E402
from envs.mec_dag_env import MecDagEnv  # noqa: E402
from utils.config_loader import load_config  # noqa: E402
from utils.seed import set_global_seed  # noqa: E402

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
    p.add_argument("--output-dir", default="outputs/paper_eval_main_rules")
    args = p.parse_args()

    import numpy as np

    eval_cfg = load_config(args.config)

    # trace-driven parameters (no-op unless env.param_source == 'realtrace')
    try:
        import realtrace_patch as _rtp
        _rtp.apply_patch(eval_cfg)
    except ImportError:
        pass
    eval_cfg["seed"] = int(args.test_seed)
    set_global_seed(args.test_seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for policy_cls in RULE_POLICIES:
        policy = policy_cls()
        env = MecDagEnv(eval_cfg, seed=args.test_seed)
        env._episode_count = 0
        rows = []
        for ep in range(args.episodes):
            env.reset()
            metrics, _ = run_episode(env, policy)
            rows.append({"episode": ep, "scenario_seed": int(env.seed + 10_000 * ep),
                         **{k: float(metrics.get(k, 0.0)) for k in BASE_METRICS}})
        summary = {k: _stats(r[k] for r in rows) for k in BASE_METRICS}
        stem = f"{policy.name}_testseed{args.test_seed}_n{args.episodes}"
        (out_dir / f"{stem}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        (out_dir / f"{stem}_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8")
        print(f"{policy.name:>14s} cost={summary['weighted_cost']['mean']:.3f}"
              f" makespan={summary['makespan']['mean']:.3f}"
              f" dvr={summary['deadline_violation_ratio']['mean']:.3f}"
              f" energy={summary['total_energy']['mean']:.2f}")


if __name__ == "__main__":
    main()
