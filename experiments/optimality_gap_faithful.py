"""Optimality gap on small instances, with the list schedulers used for the paper's rule rows.

For one scenario (``--scenario-index``): the exact optimum of the benchmark's weighted cost over
all complete task-to-server assignments is found by exhaustive enumeration (``baselines.optimal_bound``,
the same search as ``experiments/optimality_gap.py``); then the four list schedulers of
``overlay_rt/baselines`` (the implementation behind the paper's rule rows) are run on the same
scenario. One scenario per process, so that scenarios can run in parallel.

The scenario index equals the episode index that the learned methods' evaluators produce when run
with the same config and test seed, so their costs can be compared with the same optima.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--scenario-index", type=int, required=True)
    p.add_argument("--test-seed", type=int, default=2_000_003)
    p.add_argument("--max-assignments", type=int, default=1_000_000)
    p.add_argument("--output-dir", required=True)
    args = p.parse_args()

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root.parent / "overlay_rt"))  # the overlay's `baselines` package must win
    sys.path.insert(1, str(root))

    from baselines import CPOP, DLS, HEFT, PEFT, run_episode
    from baselines.optimal_bound import brute_force_optimum
    from envs.mec_dag_env import MecDagEnv
    from utils.config_loader import load_config
    from utils.seed import set_global_seed

    cfg = load_config(str(root / args.config))
    cfg["seed"] = int(args.test_seed)
    set_global_seed(args.test_seed)
    seed = int(args.test_seed) + 10_000 * args.scenario_index

    env = MecDagEnv(cfg, seed=seed)
    env._episode_count = 0
    opt = brute_force_optimum(env, max_assignments=args.max_assignments)
    if not opt["optimality_proven"]:
        raise SystemExit("search space exceeds the budget: optimum not proven")

    costs = {}
    for h in (HEFT(), PEFT(), CPOP(), DLS()):
        # run_episode() resets internally; rewind the counter so the heuristic sees episode 0
        # of this scenario, i.e. the same instance the optimum was computed on.
        env._episode_count = 0
        metrics, _ = run_episode(env, h)
        costs[h.name] = float(metrics["weighted_cost"])
        if costs[h.name] < opt["best_cost"] - 1e-9:
            raise AssertionError(f"{h.name} beat the proven optimum: instance mismatch")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    record = {
        "scenario": args.scenario_index,
        "scenario_seed": seed,
        "config": args.config,
        "n_tasks": opt["n_tasks"],
        "search_space": opt["search_space"],
        "evaluated": opt["evaluated"],
        "opt_cost": opt["best_cost"],
        "best_plan": {str(k): int(v) for k, v in opt["best_plan"].items()},
        "heuristics": costs,
    }
    (out / f"scenario_{args.scenario_index:03d}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"scenario {args.scenario_index}: opt={opt['best_cost']:.4f} "
          + " ".join(f"{k}={v:.4f}" for k, v in costs.items()))


if __name__ == "__main__":
    main()
