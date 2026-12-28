# -*- coding: utf-8 -*-
"""Fixed ali trace: every method is evaluated on the SAME held-out scenario.

All methods use the frozen held-out eval config (configs/gen_ali_v2018_test.yaml,
topology_mix: ali_v2018_test) for the environment, while each method's policy is
built/loaded from its own checkpoint config (same as the frozen paper
evaluators).  The original trace_baselines_ali.py mixed ckpt-embedded train
config (ours/mappo/marlmsr -> train split, 65 tasks) with the test config
(dtodrl/s2s/hgat -> test split, 50 tasks), so the six schedules were not
comparable.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

TEST_SEED = 2_000_003
STABLE = "configs/gen_ali_v2018_test.yaml"

CKPT = {
    "ours": ("outputs/ali_split_armY1_seed{s}/ckpt/gat_ppo_learned_ia_psc_seed{s}_pt/"
             "gat_ppo_learned_ia_psc_seed{s}_pt_iter0300.pt"),
    "marlmsr": ("outputs/ali_split_marlmsr_seed{s}/ckpt/gat_ppo_psc_seed{s}/"
                "gat_ppo_psc_seed{s}_iter0300.pt"),
    "dtodrl": ("outputs/ali_split_dtodrl_seed{s}/seed{s}/checkpoints/"
               "dtodrl_seed{s}_iter0300.pt"),
    "s2s": ("outputs/ali_split_s2s_seed{s}/checkpoints/s2s_drl_seed{s}/"
            "s2s_drl_seed{s}_iter0300.pt"),
    "hgat": "outputs/ali_split_hgat_seed{s}/ckpt/hgat_ppo_seed{s}/hgat_ppo_seed{s}_iter0300.pt",
    "mappo": "outputs/ali_split_mappo_seed{s}/ckpt/mappo_seed{s}/mappo_seed{s}_iter0300.pt",
}


def loc_of(node):
    kind, idx = node.location
    if kind == "dev":
        return "dev", int(node.app_id)
    if kind == "edge":
        return "edge", int(idx)
    return "cloud", 0


def collect(env, method):
    tasks = []
    for tid, node in env.tasks.items():
        kind, idx = loc_of(node)
        tasks.append(dict(tid=int(tid), app=int(node.app_id), res=kind,
                          res_id=int(idx), start=float(node.start_time),
                          finish=float(node.finish_time),
                          queue=float(node.queue_delay),
                          ready=float(node.ready_time),
                          cycles=float(node.cycles),
                          energy=float(node.energy)))
    apps = [dict(app=int(a.app_id), finish=float(a.finish_time),
                 deadline=float(a.deadline), ref=float(a.ref_time),
                 n_tasks=int(a.n_tasks)) for a in env.apps]
    return dict(method=method, makespan=float(env.t), n_edges=int(env.M),
                apps=apps, tasks=tasks)


def metrics_of(info):
    m = info.get("episode_metrics", {})
    keys = ("makespan", "weighted_cost", "avg_completion_time", "total_energy",
            "deadline_violation_ratio", "cloud_usage_ratio",
            "edge_load_balance_cv", "completion_p90")
    return {k: float(m.get(k, 0.0)) for k in keys}


def rollout(env, policy, featurizer):
    env._episode_count = 0
    env.reset()
    done, info, n_dec = False, {}, 0
    while not done:
        obs = featurizer(env)
        actions = policy.act_greedy(obs)
        n_dec += 1
        _, _, _, done, info = env.step(actions)
    return info, n_dec


def build_and_run(method, seed, device="cpu"):
    import torch

    from envs.featurizer import Featurizer
    from envs.mec_dag_env import MecDagEnv
    from utils.config_loader import load_config
    from utils.seed import set_global_seed

    ckpt_path = ROOT / CKPT[method].format(s=seed)
    if not ckpt_path.exists():
        raise FileNotFoundError(ckpt_path)
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    ckpt_cfg = copy.deepcopy(ckpt.get("config", {}))
    train_seed = int(ckpt_cfg.get("seed", seed))

    set_global_seed(TEST_SEED)
    torch.manual_seed(TEST_SEED)

    # Environment config: the frozen held-out test config for EVERY method.
    eval_cfg = load_config(str(ROOT / STABLE))
    eval_cfg["seed"] = TEST_SEED

    if method in ("ours", "marlmsr"):
        from experiments.evaluate_paper import _build_method, _restore_schedule
        probe = MecDagEnv(eval_cfg, seed=TEST_SEED)
        probe.reset()
        coord = "full" if method == "ours" else "gat"
        policy = _build_method(coord, probe, ckpt_cfg, train_seed)
        policy.load_state_dict(ckpt["policy_state_dict"], strict=True)
        policy.to_device(device)
        policy.eval()
        _restore_schedule(policy, ckpt_cfg, int(ckpt.get("iteration", 0)), 1.0)
        feat_cfg = ckpt_cfg

    elif method == "mappo":
        from models.policies import build_policy
        probe = MecDagEnv(eval_cfg, seed=TEST_SEED)
        probe.reset()
        policy = build_policy("mappo", probe, ckpt_cfg)
        policy.load_state_dict(ckpt["policy_state_dict"], strict=True)
        policy.to_device(device)
        policy.eval()
        feat_cfg = ckpt_cfg

    elif method in ("s2s", "hgat"):
        meta = ckpt_cfg.get("strong_baseline", {})
        if meta:
            eval_cfg["strong_baseline"] = meta
        if method == "s2s":
            from baselines.strong.s2s_drl import build_s2s_policy as build
        else:
            from baselines.strong.hgat_ppo import build_hgat_policy as build
        probe = MecDagEnv(eval_cfg, seed=TEST_SEED)
        probe.reset()
        policy = build(probe, eval_cfg).to_device(device)
        policy.load_state_dict(ckpt["policy_state_dict"], strict=True)
        policy.eval()
        feat_cfg = eval_cfg

    elif method == "dtodrl":
        from baselines.strong.dtodrl import build_dtodrl_policy
        probe = MecDagEnv(eval_cfg, seed=TEST_SEED)
        probe.reset()
        policy = build_dtodrl_policy(probe, eval_cfg).to_device(device)
        state = ckpt.get("policy_state_dict", ckpt.get("policy", ckpt.get("model", ckpt)))
        missing, unexpected = policy.load_state_dict(state, strict=False)
        if unexpected:
            raise RuntimeError("unexpected keys: %s" % (unexpected[:5],))
        policy.eval()
        feat_cfg = eval_cfg
    else:
        raise ValueError(method)

    env = MecDagEnv(eval_cfg, seed=TEST_SEED)
    featurizer = Featurizer(feat_cfg)
    info, n_dec = rollout(env, policy, featurizer)
    trace = collect(env, method)
    trace["metrics"] = metrics_of(info)
    trace["decisions"] = n_dec
    trace["train_seed"] = train_seed
    trace["ckpt"] = str(ckpt_path.relative_to(ROOT))
    trace["ckpt_iteration"] = int(ckpt.get("iteration", -1))
    print("%-8s cost=%.4f makespan=%.3f tasks=%d t=%s" % (
        method, trace["metrics"]["weighted_cost"], trace["makespan"],
        len(trace["tasks"]), trace["ckpt_iteration"]))
    return trace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="ours,dtodrl,s2s,hgat,mappo,marlmsr")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="outputs/trace/trace_seed0.json")
    args = ap.parse_args()

    out = {"test_seed": TEST_SEED, "episode": 0, "train_seed": args.seed, "runs": {}}
    for m in [x.strip() for x in args.methods.split(",") if x.strip()]:
        try:
            out["runs"][m] = build_and_run(m, args.seed, args.device)
        except Exception as exc:  # noqa: BLE001
            print("[FAIL] %s: %s" % (m, exc))
    p = ROOT / args.out
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out), encoding="utf-8")
    print("wrote", p, "methods:", sorted(out["runs"]))


if __name__ == "__main__":
    main()
