"""Unified frozen-checkpoint evaluator for the formal HIA/PSC paper experiments."""

from __future__ import annotations

import argparse
import copy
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
    raise RuntimeError("Could not locate the project root.")


ROOT = _project_root()
sys.path.insert(0, str(ROOT))

from envs.featurizer import Featurizer
from envs.mec_dag_env import MecDagEnv
from models.policies import build_policy
from utils.config_loader import load_config
from utils.runtime import configure_torch
from utils.seed import set_global_seed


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
    "ia_shared_intentions",
    "ia_overflow_tasks",
    "ia_conflict_rate",
    "ia_rerouted_edge",
    "ia_rerouted_cloud",
    "ia_rerouted_local",
]


def _torch_load(path: str, device: str):
    import torch
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def _build_method(method: str, env: MecDagEnv, cfg: dict, seed: int):
    policy = build_policy("gat_ppo", env, cfg)
    if method == "heuristic_ia":
        from coordinators.intention_arbitration import build_coordinator
        policy = build_coordinator(policy, cfg, seed=seed)
    elif method in ("learned_ia", "full"):
        from coordinators.learned_arbitration import build_learned_coordinator
        policy = build_learned_coordinator(policy, cfg, seed=seed)
    elif method != "gat":
        raise ValueError(f"Unknown method: {method}")
    return policy


def _validate_checkpoint(method: str, ckpt: dict, expected_iteration: int | None):
    if "policy_state_dict" not in ckpt:
        raise KeyError("Checkpoint has no policy_state_dict.")

    iteration = int(ckpt.get("iteration", -1))
    if expected_iteration is not None and iteration != expected_iteration:
        raise ValueError(
            f"Checkpoint iteration is {iteration}, expected {expected_iteration}. "
            "Do not accidentally use a best/early checkpoint."
        )

    psc_cfg = ckpt.get("psc_config")
    if method in ("learned_ia", "full") and psc_cfg is None:
        raise ValueError(
            f"{method} expects a checkpoint produced by train_psc.py "
            "(psc_config missing)."
        )
    if method == "full" and not bool(psc_cfg.get("enabled", False)):
        raise ValueError("full requested, but checkpoint says PSC is disabled.")
    if method == "learned_ia" and bool(psc_cfg.get("enabled", False)):
        raise ValueError("learned_ia requested, but checkpoint says PSC is enabled.")


def _restore_schedule(policy, cfg: dict, iteration: int, schedule_progress):
    if not hasattr(policy, "set_iteration") and not hasattr(policy, "set_progress"):
        return

    anneal_iters = int(cfg.get("ia", {}).get("anneal_iters", 0))
    if anneal_iters > 0 and hasattr(policy, "set_iteration"):
        policy.set_iteration(iteration)
        return

    if schedule_progress is not None and hasattr(policy, "set_progress"):
        if not 0.0 <= schedule_progress <= 1.0:
            raise ValueError("--schedule-progress must be in [0, 1].")
        policy.set_progress(float(schedule_progress))
        return

    # Heuristic IA uses epsilon=0 in act_greedy(), so its schedule does not
    # affect deterministic evaluation. Learned IA prior/residual weights do.
    if getattr(policy, "name", "") == "learned_ia":
        raise ValueError(
            "Learned IA uses a fractional schedule and its schedule state is "
            "not in state_dict. Supply --schedule-progress explicitly."
        )


def _evaluate_episodes(env: MecDagEnv, policy, featurizer: Featurizer, n_episodes: int):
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
        ia_shared = 0
        ia_overflow = 0
        reroute_edge = 0
        reroute_cloud = 0
        reroute_local = 0

        while not done:
            obs = featurizer(env)
            decision_epochs += 1
            ready_task_decisions += len(obs.ready_tids)

            actions = policy.act_greedy(obs)

            st = getattr(policy, "last_stats", None)
            if st is not None:
                ia_shared += int(
                    getattr(st, "n_intended_edge", 0)
                    + getattr(st, "n_intended_cloud", 0)
                )
                ia_overflow += int(getattr(st, "n_overflow", 0))
                reroute_edge += int(getattr(st, "n_rerouted_edge", 0))
                reroute_cloud += int(getattr(st, "n_rerouted_cloud", 0))
                reroute_local += int(getattr(st, "n_rerouted_local", 0))

            _, _, _, done, info = env.step(actions)
            projected_tasks += int(info.get("projected_count", 0))

        m = info.get("episode_metrics", {})
        row = {
            "episode": ep,
            "scenario_seed": scenario_seed,
            **{k: float(m.get(k, 0.0)) for k in BASE_METRICS},
            "decision_epochs": int(decision_epochs),
            "ready_task_decisions": int(ready_task_decisions),
            "projected_tasks": int(projected_tasks),
            "projection_task_rate": float(
                projected_tasks / max(ready_task_decisions, 1)
            ),
            "ia_shared_intentions": int(ia_shared),
            "ia_overflow_tasks": int(ia_overflow),
            "ia_conflict_rate": float(ia_overflow / max(ia_shared, 1)),
            "ia_rerouted_edge": int(reroute_edge),
            "ia_rerouted_cloud": int(reroute_cloud),
            "ia_rerouted_local": int(reroute_local),
        }
        rows.append(row)

    return rows


def _stats(values):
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


def main():
    p = argparse.ArgumentParser(
        description="Unified deterministic evaluator for formal paper checkpoints."
    )
    p.add_argument(
        "--method",
        required=True,
        choices=["gat", "heuristic_ia", "learned_ia", "full"],
    )
    p.add_argument("--checkpoint", required=True)
    p.add_argument(
        "--config",
        default=None,
        help="Evaluation-environment YAML; default = checkpoint embedded config.",
    )
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--test-seed", type=int, default=2_000_003)
    p.add_argument("--device", default="auto")
    p.add_argument("--output-dir", default="outputs/paper_eval")
    p.add_argument("--expected-iteration", type=int, default=300)
    p.add_argument("--schedule-progress", type=float, default=None)
    args = p.parse_args()

    if args.episodes <= 0:
        raise ValueError("--episodes must be positive.")

    import torch

    ckpt = _torch_load(args.checkpoint, "cpu")
    _validate_checkpoint(args.method, ckpt, args.expected_iteration)

    policy_cfg = ckpt.get("config")
    if not isinstance(policy_cfg, dict):
        raise ValueError("Checkpoint has no usable embedded config.")
    policy_cfg = copy.deepcopy(policy_cfg)

    eval_cfg = load_config(args.config) if args.config else copy.deepcopy(policy_cfg)

    # trace-driven parameters (no-op unless env.param_source == 'realtrace')
    try:
        import realtrace_patch as _rtp
        _rtp.apply_patch(eval_cfg)
    except ImportError:
        pass
    iteration = int(ckpt.get("iteration", 0))
    train_seed = int(policy_cfg.get("seed", -1))

    eval_cfg["seed"] = int(args.test_seed)
    device = configure_torch(torch, policy_cfg, args.device)
    set_global_seed(args.test_seed)

    build_env = MecDagEnv(eval_cfg, seed=args.test_seed)
    build_env.reset()
    policy = _build_method(args.method, build_env, policy_cfg, train_seed)

    try:
        policy.load_state_dict(ckpt["policy_state_dict"], strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            "Checkpoint/policy mismatch. Check --method and code version.\n" + str(exc)
        ) from exc

    policy.to_device(device)
    _restore_schedule(policy, policy_cfg, iteration, args.schedule_progress)
    policy.eval()

    # Freeze feature normalization to the training/checkpoint config.
    featurizer = Featurizer(policy_cfg)
    eval_env = MecDagEnv(eval_cfg, seed=args.test_seed)
    import os as _os
    _dump_path = _os.environ.get("DSH_COST_DUMP")
    if _dump_path:
        from experiments.cost_dump import install_recorder as _install
        _install()
    rows = _evaluate_episodes(eval_env, policy, featurizer, args.episodes)
    if _dump_path:
        from experiments.cost_dump import install_recorder as _install2, save_dump as _save
        _save(_dump_path, _install2(), rows, eval_env)
        print(f"[cost-dump] {_dump_path}", flush=True)

    summary = {
        key: _stats(row[key] for row in rows)
        for key in BASE_METRICS + MECH_METRICS
    }

    metadata = {
        "method": args.method,
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_iteration": iteration,
        "training_seed": train_seed,
        "test_seed": int(args.test_seed),
        "episodes": int(args.episodes),
        "device": device,
        "evaluation_config": (
            str(Path(args.config).resolve())
            if args.config
            else "checkpoint_embedded"
        ),
        "feature_normalization": "checkpoint_embedded_config",
        "psc_training_enabled": bool(
            ckpt.get("psc_config", {}).get("enabled", False)
        ),
    }

    stem = (
        f"{args.method}_trainseed{train_seed}_iter{iteration:04d}_"
        f"testseed{args.test_seed}_n{args.episodes}"
    )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"{stem}.jsonl"
    summary_path = out_dir / f"{stem}_summary.json"

    with jsonl_path.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"kind": "metadata", **metadata}) + "\n")
        for row in rows:
            f.write(json.dumps({"kind": "episode", **row}) + "\n")

    with summary_path.open("w", encoding="utf-8") as f:
        json.dump({"metadata": metadata, "summary": summary}, f, indent=2)

    print("== paper evaluation complete ==")
    print(f"method:       {args.method}")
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
        "ia_conflict_rate",
    ]:
        s = summary[key]
        print(f"{key:<28} {s['mean']:.6f} ± {s['sd']:.6f}")

    print(f"episodes JSONL: {jsonl_path}")
    print(f"summary JSON:   {summary_path}")


if __name__ == "__main__":
    main()
