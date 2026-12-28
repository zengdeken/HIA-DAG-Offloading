"""Optimality-gap study: exact optimum vs. heuristics on small instances.

For every scenario the exact optimum is obtained by exhaustive enumeration of
the joint offloading assignment (see ``baselines/optimal_bound.py``).  We then
report each heuristic's relative gap ``(C_heur - C*) / C*``.  Scenarios whose
search space exceeds the node budget are marked ``proven = False`` and are
excluded from the gap statistics by default, so every reported number is backed
by a proven optimum.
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/conflict_stress_cost_stable.yaml")
    p.add_argument("--scenarios", type=int, default=20)
    p.add_argument("--test-seed", type=int, default=2_000_003)
    p.add_argument("--n-tasks", type=int, default=4,
                   help="tasks per app in the reduced instance")
    p.add_argument("--n-edges", type=int, default=2)
    p.add_argument("--n-apps", type=int, default=1)
    p.add_argument("--max-assignments", type=int, default=300_000)
    p.add_argument("--output", default="outputs/optimality_gap.json")
    args = p.parse_args()

    import numpy as np

    from baselines import CPOP, DLS, HEFT, PEFT, run_episode
    from baselines.optimal_bound import brute_force_optimum
    from envs.mec_dag_env import MecDagEnv
    from utils.config_loader import load_config
    from utils.seed import set_global_seed

    cfg = load_config(args.config)
    cfg["env"]["n_apps"] = int(args.n_apps)
    cfg["env"]["tasks_per_app"] = [args.n_tasks, args.n_tasks]
    cfg["env"]["n_layers"] = [max(2, args.n_tasks // 2), max(2, args.n_tasks // 2)]
    cfg["env"]["n_edges"] = int(args.n_edges)
    cfg["seed"] = int(args.test_seed)
    set_global_seed(args.test_seed)

    heuristics = [HEFT(), PEFT(), CPOP(), DLS()]
    records = []

    for s in range(args.scenarios):
        env = MecDagEnv(cfg, seed=args.test_seed + 10_000 * s)
        env._episode_count = 0
        opt = brute_force_optimum(env, max_assignments=args.max_assignments)
        row = {"scenario": s, "scenario_seed": int(args.test_seed + 10_000 * s),
               "opt_cost": opt["best_cost"],
               "optimality_proven": opt["optimality_proven"],
               "evaluated": opt["evaluated"],
               "search_space": opt["search_space"],
               "n_tasks": opt["n_tasks"]}
        for h in heuristics:
            # run_episode() resets internally, so the counter must be rewound
            # and reset() must NOT be called here -- otherwise the heuristic
            # would be scored on episode index+1 while the optimum used index 0.
            env._episode_count = 0
            metrics, _ = run_episode(env, h)
            c = float(metrics["weighted_cost"])
            row[f"{h.name}_cost"] = c
            row[f"{h.name}_gap"] = (
                (c - opt["best_cost"]) / opt["best_cost"]
                if opt["best_cost"] > 0 else float("nan"))
        negative = [h.name for h in heuristics if row[f"{h.name}_gap"] < -1e-9]
        if negative and opt["optimality_proven"]:
            # A heuristic beating a *proven* optimum means the two were scored on
            # different instances or the cost function is stateful.  Fail loudly
            # rather than publish a negative gap.
            raise AssertionError(
                f"scenario {s}: {negative} beat the proven optimum "
                f"({opt['best_cost']:.6f}) -- instance mismatch")
        records.append(row)
        print(f"scenario {s:>2d}: opt={opt['best_cost']:.4f} "
              f"proven={opt['optimality_proven']} | " +
              " ".join(f"{h.name}={row[f'{h.name}_cost']:.4f}"
                       f"(+{100 * row[f'{h.name}_gap']:.1f}%)" for h in heuristics),
              flush=True)

    proven = [r for r in records if r["optimality_proven"]]
    summary = {"n_scenarios": len(records),
               "n_proven": len(proven),
               "n_tasks": int(args.n_tasks),
               "n_edges": int(args.n_edges),
               "heuristics": {}}
    for h in heuristics:
        gaps = np.asarray([r[f"{h.name}_gap"] for r in proven], dtype=float)
        costs = np.asarray([r[f"{h.name}_cost"] for r in proven], dtype=float)
        if gaps.size:
            summary["heuristics"][h.name] = {
                "mean_cost": float(costs.mean()),
                "mean_gap_pct": float(100.0 * gaps.mean()),
                "median_gap_pct": float(100.0 * np.median(gaps)),
                "max_gap_pct": float(100.0 * gaps.max()),
                "n": int(gaps.size),
            }
    opt_costs = np.asarray([r["opt_cost"] for r in proven], dtype=float)
    if opt_costs.size:
        summary["opt_mean_cost"] = float(opt_costs.mean())

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "records": records}, indent=2),
                   encoding="utf-8")

    print("\n== summary (proven optima only) ==")
    print(f"proven {len(proven)}/{len(records)} scenarios, "
          f"opt mean cost {summary.get('opt_mean_cost', float('nan')):.4f}")
    for name, st in summary["heuristics"].items():
        print(f"{name:>6s} mean={st['mean_cost']:.4f} "
              f"gap={st['mean_gap_pct']:.2f}% (median {st['median_gap_pct']:.2f}%, "
              f"max {st['max_gap_pct']:.2f}%)")


if __name__ == "__main__":
    main()
