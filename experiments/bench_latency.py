"""Decision-latency benchmark: ours (GAT + learned arbitration) vs DTODRL.

Measures the deployment-path cost of one decision epoch, i.e. the call that
turns the current graph observation into an action dict:

    obs = featurizer(env)          # not timed (identical for both methods)
    actions = policy.act_greedy(obs)   # <-- timed

Protocol
--------
* CPU only, ``torch.set_num_threads(1)`` (the honest single-core number; GPU
  batching would flatter both sides equally and is not the deployment regime).
* Observations are collected from *real* episodes produced by each policy, so
  the ready-set sizes are the ones that policy actually faces. Both methods see
  the same scenario stream (``test_seed`` walk), hence comparable row counts.
* Warm up on the whole trace once, then report the best and mean of ``--reps``
  full passes over the trace.

Usage
-----
    python experiments/bench_latency.py --kind ours \
        --checkpoint outputs/armT_score128x3_seed0/ckpt/*/swa3_iter0300.pt \
        --config outputs/.../cfg.yaml --env-config configs/scaleapp10.yaml \
        --episodes 3 --reps 5 --out outputs/bench/ours_h64_apps10.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def _project_root() -> Path:
    here = Path(__file__).resolve().parent
    for cand in [here, *here.parents]:
        if (cand / "algorithms").is_dir() and (cand / "configs").is_dir():
            return cand
    raise RuntimeError("project root not found")


ROOT = _project_root()
import sys

sys.path.insert(0, str(ROOT))


def collect_trace(env, featurizer, policy, episodes: int):
    """Run episodes with the deployed greedy policy; record every observation."""
    traces = []
    env._episode_count = 0
    for _ in range(episodes):
        env.reset()
        obs = featurizer(env)
        n_epochs = 0
        n_rows = 0
        while True:
            n_epochs += 1
            n_rows += len(obs.ready_tids)
            traces.append(obs)
            actions = policy.act_greedy(obs)
            _, _, _, done, _ = env.step(actions)
            if done:
                break
            obs = featurizer(env)
        traces.append(("__ep__", n_epochs, n_rows))
    return traces


def time_trace(obs_list, policy, reps: int):
    # warm-up pass (compiles/caches whatever is lazily built)
    for o in obs_list:
        policy.act_greedy(o)
    per_pass = []
    for _ in range(reps):
        t0 = time.perf_counter()
        for o in obs_list:
            policy.act_greedy(o)
        per_pass.append((time.perf_counter() - t0) * 1000.0)  # ms
    arr = sorted(per_pass)
    n = len(obs_list)
    return {
        "reps": reps,
        "n_epochs": n,
        "ms_total_best": arr[0],
        "ms_total_mean": sum(arr) / len(arr),
        "ms_per_epoch_best": arr[0] / n,
        "ms_per_epoch_mean": (sum(arr) / len(arr)) / n,
    }


def time_net(obs_list, policy, reps: int):
    """Time only the neural forward (no decode loop), same protocol."""
    net = getattr(policy, "net", None)
    if net is None:
        return {"net": None}
    import torch

    with torch.no_grad():
        for o in obs_list:
            net(o)
        per_pass = []
        for _ in range(reps):
            t0 = time.perf_counter()
            for o in obs_list:
                net(o)
            per_pass.append((time.perf_counter() - t0) * 1000.0)
    arr = sorted(per_pass)
    n = len(obs_list)
    return {
        "net": "policy.net",
        "net_ms_per_epoch_best": arr[0] / n,
        "net_ms_per_epoch_mean": (sum(arr) / len(arr)) / n,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["ours", "dtodrl"], required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", required=True,
                    help="config used to rebuild the architecture / load the ckpt")
    ap.add_argument("--env-config", default=None,
                    help="optional env override for scale sweeps (default: --config)")
    ap.add_argument("--method", default="full",
                    help="ours only: full | learned_ia (must match ckpt PSC flag)")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--test-seed", type=int, default=2_000_003)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--split-net", action="store_true", help="also time the bare neural forward")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import torch

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1) if hasattr(torch, "set_num_interop_threads") else None

    from envs.featurizer import Featurizer
    from envs.mec_dag_env import MecDagEnv
    from utils.config_loader import load_config
    from utils.seed import set_global_seed

    cfg_arch = load_config(args.config)
    cfg_env = load_config(args.env_config) if args.env_config else cfg_arch
    cfg_env["seed"] = int(args.test_seed)
    set_global_seed(args.test_seed)
    torch.manual_seed(args.test_seed)

    env = MecDagEnv(cfg_env, seed=args.test_seed)
    env.reset()

    if args.kind == "ours":
        from coordinators.learned_arbitration import build_learned_coordinator
        from models.policies import build_policy

        policy = build_policy("gat_ppo", env, cfg_arch)
        policy = build_learned_coordinator(policy, cfg_arch, seed=int(args.test_seed))
    else:
        from baselines.strong.dtodrl import build_dtodrl_policy

        policy = build_dtodrl_policy(env, cfg_arch)

    policy = policy.to_device("cpu")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = ckpt.get("policy_state_dict", ckpt.get("policy", ckpt.get("model", ckpt)))
    missing, unexpected = policy.load_state_dict(state, strict=False)
    if unexpected:
        raise SystemExit(f"error: unexpected keys: {unexpected[:6]}")
    policy.eval()

    if hasattr(policy, "set_iteration"):
        policy.set_iteration(int(ckpt.get("iteration", 300)))

    featurizer = Featurizer(cfg_env)
    raw = collect_trace(env, featurizer, policy, args.episodes)
    obs_list = [t for t in raw if not isinstance(t, tuple)]
    ep_stats = [t for t in raw if isinstance(t, tuple)]

    n_params = int(sum(p.numel() for p in policy.parameters()))
    res = {
        "kind": args.kind,
        "checkpoint": str(args.checkpoint),
        "config": args.config,
        "env_config": args.env_config or args.config,
        "n_params": n_params,
        "threads": args.threads,
        "episodes": args.episodes,
        "episode_epochs": [s[1] for s in ep_stats],
        "episode_rows": [s[2] for s in ep_stats],
        "rows_total": sum(s[2] for s in ep_stats),
    }
    res.update(time_trace(obs_list, policy, args.reps))
    res["ms_per_row_best"] = res["ms_total_best"] / max(1, res["rows_total"])
    res["ms_per_row_mean"] = res["ms_total_mean"] / max(1, res["rows_total"])
    if args.split_net:
        res.update(time_net(obs_list, policy, args.reps))

    print(json.dumps(res, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
