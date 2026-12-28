"""Frozen held-out evaluation for flat learned baselines (mappo / ppo_flat).

Mirrors experiments/evaluate_paper.py exactly (same 200 held-out scenarios,
same metric rows and summary format) but builds a flat policy instead of the
GAT backbone, so flat baselines land in the same paper table.
"""
import argparse
import copy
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_paper import (  # noqa: E402
    BASE_METRICS,
    MECH_METRICS,
    _evaluate_episodes,
    _stats,
    _torch_load,
)
from envs.featurizer import Featurizer  # noqa: E402
from envs.mec_dag_env import MecDagEnv  # noqa: E402
from models.policies import build_policy  # noqa: E402
from utils.config_loader import load_config  # noqa: E402
from utils.runtime import configure_torch  # noqa: E402
from utils.seed import set_global_seed  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", default="mappo", choices=["mappo", "ppo_flat"])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config", default=None,
                   help="default = checkpoint embedded config")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--test-seed", type=int, default=2_000_003)
    p.add_argument("--device", default="auto")
    p.add_argument("--output-dir", default="outputs/paper_eval_main_flat")
    p.add_argument("--expected-iteration", type=int, default=300)
    args = p.parse_args()

    import torch

    ckpt = _torch_load(args.checkpoint, "cpu")
    if "policy_state_dict" not in ckpt:
        raise KeyError("Checkpoint has no policy_state_dict.")
    iteration = int(ckpt.get("iteration", -1))
    if args.expected_iteration is not None and iteration != args.expected_iteration:
        raise ValueError(
            f"Checkpoint iteration is {iteration}, expected "
            f"{args.expected_iteration}. Do not accidentally use best/last."
        )
    policy_cfg = ckpt.get("config")
    if not isinstance(policy_cfg, dict):
        raise ValueError("Checkpoint has no usable embedded config.")
    policy_cfg = copy.deepcopy(policy_cfg)

    eval_cfg = load_config(args.config) if args.config else copy.deepcopy(policy_cfg)
    eval_cfg["seed"] = int(args.test_seed)
    train_seed = int(policy_cfg.get("seed", -1))

    device = configure_torch(torch, policy_cfg, args.device)
    set_global_seed(args.test_seed)
    build_env = MecDagEnv(eval_cfg, seed=args.test_seed)
    build_env.reset()
    policy = build_policy(args.algo, build_env, policy_cfg)
    try:
        policy.load_state_dict(ckpt["policy_state_dict"], strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            "Checkpoint/policy mismatch. Check --algo and code version.\n" + str(exc)
        ) from exc
    policy.to_device(device)
    policy.eval()

    featurizer = Featurizer(policy_cfg)
    eval_env = MecDagEnv(eval_cfg, seed=args.test_seed)
    rows = _evaluate_episodes(eval_env, policy, featurizer, args.episodes)

    summary = {k: _stats(r[k] for r in rows)
               for k in BASE_METRICS + MECH_METRICS}
    metadata = {
        "method": args.algo,
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_iteration": iteration,
        "training_seed": train_seed,
        "test_seed": int(args.test_seed),
        "episodes": int(args.episodes),
        "device": device,
        "evaluation_config": (str(Path(args.config).resolve())
                              if args.config else "checkpoint_embedded"),
    }

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = (f"{args.algo}_trainseed{train_seed}_iter{iteration:04d}_"
            f"testseed{args.test_seed}_n{args.episodes}")
    (out_dir / f"{stem}.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    (out_dir / f"{stem}_summary.json").write_text(
        json.dumps({"metadata": metadata, "summary": summary}, indent=2),
        encoding="utf-8")

    print(f"== {args.algo} seed{train_seed} ==")
    for k in ("weighted_cost", "makespan", "avg_completion_time",
              "deadline_violation_ratio", "total_energy"):
        s = summary[k]
        print(f"  {k:<26} {s['mean']:.4f} +/- {s['sd']:.4f}")
    print(f"episodes JSONL: {out_dir / (stem + '.jsonl')}")
    print(f"summary JSON:   {out_dir / (stem + '_summary.json')}")


if __name__ == "__main__":
    main()
