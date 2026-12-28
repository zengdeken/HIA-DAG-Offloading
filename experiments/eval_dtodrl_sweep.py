"""Cloud-sweep evaluator for the DTODRL baseline.

Identical to experiments/eval_dtodrl.py except:
  * the featurizer is built from the ARCHITECTURE config (--config-arch), so
    feature normalization is frozen at training-time scales -- the same
    convention evaluate_paper.py uses for HIA (its featurizer is frozen at the
    checkpoint-embedded config).  Under this convention both methods view the
    perturbed cloud through training-time normalization, which is the
    'deployment does not re-fit scalers' semantics claimed in the paper.
  * --config only changes the ENVIRONMENT (cloud parallelism / wan_bw).

Everything else (episode loop, scenario stream, metrics, DSH_COST_DUMP hook)
is byte-identical to eval_dtodrl.py so numbers remain comparable.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


def _project_root() -> Path:
    here = Path(__file__).resolve().parent
    for cand in [here, *here.parents]:
        if (cand / "algorithms").is_dir() and (cand / "configs").is_dir():
            return cand
    raise RuntimeError("project root not found")


ROOT = _project_root()
sys.path.insert(0, str(ROOT))

METRICS = ["makespan", "avg_completion_time", "weighted_cost", "mean_app_reward",
           "app_cost_std", "max_app_cost", "completion_p90",
           "deadline_violation_ratio", "edge_load_balance_cv",
           "resource_load_balance_cv", "cloud_usage_ratio", "total_energy"]


def _stats(vals):
    import numpy as np
    a = np.asarray(list(vals), dtype=float)
    n = len(a)
    m = float(a.mean()) if n else 0.0
    sd = float(a.std(ddof=1)) if n > 1 else 0.0
    half = 1.96 * sd / math.sqrt(n) if n > 1 else 0.0
    return {"n": n, "mean": m, "sd": sd, "ci95_low": m - half, "ci95_high": m + half}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/conflict_stress_cost_stable.yaml")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config-arch", default="configs/conflict_stress_cost_stable.yaml",
                   help="config used for (a) architecture rebuild and (b) frozen "
                        "feature normalization; default = training env config")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--test-seed", type=int, default=2_000_003)
    p.add_argument("--device", default="auto")
    p.add_argument("--output-dir", required=True)
    args = p.parse_args()

    import torch

    from baselines.strong.dtodrl import build_dtodrl_policy
    from envs.featurizer import Featurizer
    from envs.mec_dag_env import MecDagEnv
    from utils.config_loader import load_config
    from utils.seed import set_global_seed

    cfg_eval = load_config(args.config)
    cfg_arch = load_config(args.config_arch)
    cfg_eval["seed"] = int(args.test_seed)
    set_global_seed(args.test_seed)
    torch.manual_seed(args.test_seed)

    device = "cuda" if (args.device == "auto" and torch.cuda.is_available())         else ("cpu" if args.device == "auto" else args.device)

    env = MecDagEnv(cfg_eval, seed=args.test_seed)
    env.reset()
    policy = build_dtodrl_policy(env, cfg_arch).to_device(device)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    state = ckpt.get("policy_state_dict", ckpt.get("policy", ckpt.get("model", ckpt)))
    missing, unexpected = policy.load_state_dict(state, strict=False)
    if unexpected:
        raise SystemExit(f"error: unexpected keys in checkpoint: {unexpected[:5]}")
    if missing:
        # Architecture is config-independent (Table II defaults), so any missing
        # key means wrong code version -- fail loudly instead of silently.
        raise SystemExit(f"error: {len(missing)} keys missing from checkpoint: {missing[:5]}")
    policy.eval()

    # Frozen normalization: scalers from the ARCH config (training-time scales),
    # matching evaluate_paper.py's featurizer convention for HIA.
    featurizer = Featurizer(cfg_arch)
    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    import os as _os
    _dump_path = _os.environ.get("DSH_COST_DUMP")
    if _dump_path:
        from experiments.cost_dump import install_recorder as _install
        _install()
    rows = []
    env._episode_count = 0
    for ep in range(args.episodes):
        env.reset()
        done = False
        info = {}
        while not done:
            obs = featurizer(env)
            actions = policy.act_greedy(obs)
            _, _, _, done, info = env.step(actions)
        m = info["episode_metrics"]
        rows.append({"episode": ep,
                     "scenario_seed": int(env.seed + 10_000 * ep),
                     **{k: float(m.get(k, 0.0)) for k in METRICS}})
        if (ep + 1) % 50 == 0:
            print(f"  {ep + 1}/{args.episodes} episodes", flush=True)

    if _dump_path:
        from experiments.cost_dump import install_recorder as _install2, save_dump as _save
        _save(_dump_path, _install2(), rows, env)
        print(f"[cost-dump] {_dump_path}", flush=True)
    summary = {k: _stats(r[k] for r in rows) for k in METRICS}
    stem = f"dtodrl_testseed{args.test_seed}_n{args.episodes}"
    (out_dir / f"{stem}.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    (out_dir / f"{stem}_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\ndtodrl cost={summary['weighted_cost']['mean']:.4f} "
          f"+/-{summary['weighted_cost']['sd']:.4f} "
          f"makespan={summary['makespan']['mean']:.3f} "
          f"dvr={summary['deadline_violation_ratio']['mean']:.3f} "
          f"cloud={summary['cloud_usage_ratio']['mean']:.4f}")
    print(f"featurizer normalized with ARCH config: {args.config_arch}")
    print(f"env config: {args.config}")


if __name__ == "__main__":
    main()
