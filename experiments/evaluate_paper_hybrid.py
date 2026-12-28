"""Hybrid decoding for HIA checkpoints: contention-gated deferral to a list scheduler.

At every decision epoch the learned policy (actor intentions + learned arbitration) runs exactly as
in ``experiments/evaluate_paper.py``. If its intentions cause no admission conflict in that epoch
(``policy.last_stats.n_overflow == 0``), the joint action is replaced by the placement that a list
scheduler computes for the same ready set (``overlay_rt/baselines``, the implementation used for the
rule baselines). Otherwise the learned arbitration's action is used. No weights are changed and
``experiments/evaluate_paper.py`` is not modified.

``--gate never_rule`` reproduces ``evaluate_paper.py``; ``--gate always_rule`` reproduces the rule
baseline evaluated with ``overlay_rt/eval_rules_faithful.py``. Both are harness self-checks.

Usage:
    python experiments/evaluate_paper_hybrid.py --method-check full --checkpoint <swa3 ckpt> \
        --config configs/gen_topo_chain.yaml --fallback peft --output-dir <dir>
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

OVERLAY = Path(__file__).resolve().parents[2] / "overlay_rt"


def main():
    p = argparse.ArgumentParser(description="Contention-gated hybrid decoding for HIA checkpoints.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config", default=None)
    p.add_argument("--fallback", default="peft", help="list scheduler used in conflict-free epochs")
    p.add_argument("--gate", choices=["overflow", "never_rule", "always_rule"], default="overflow")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--test-seed", type=int, default=2_000_003)
    p.add_argument("--device", default="auto")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--expected-iteration", type=int, default=300)
    p.add_argument("--schedule-progress", type=float, default=None)
    args = p.parse_args()

    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(OVERLAY))  # the overlay's `baselines` package must win over the project copy
    sys.path.insert(1, str(root))

    import torch

    from baselines import RULE_POLICIES
    from envs.featurizer import Featurizer
    from envs.mec_dag_env import MecDagEnv
    from experiments import evaluate_paper as ep
    from utils.config_loader import load_config
    from utils.runtime import configure_torch
    from utils.seed import set_global_seed

    policies = {cls.name: cls for cls in RULE_POLICIES}
    if args.fallback not in policies:
        raise SystemExit(f"unknown fallback {args.fallback!r}; have {sorted(policies)}")
    rule = policies[args.fallback]()

    ckpt = ep._torch_load(args.checkpoint, "cpu")
    ep._validate_checkpoint("full", ckpt, args.expected_iteration)
    policy_cfg = copy.deepcopy(ckpt["config"])
    eval_cfg = load_config(args.config) if args.config else copy.deepcopy(policy_cfg)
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
    policy = ep._build_method("full", build_env, policy_cfg, train_seed)
    policy.load_state_dict(ckpt["policy_state_dict"], strict=True)
    policy.to_device(device)
    ep._restore_schedule(policy, policy_cfg, iteration, args.schedule_progress)
    policy.eval()

    featurizer = Featurizer(policy_cfg)
    env = MecDagEnv(eval_cfg, seed=args.test_seed)

    rows = []
    env._episode_count = 0
    for e in range(args.episodes):
        scenario_seed = int(env.seed + 10_000 * e)
        env.reset()
        done = False
        info = {}
        epochs = rule_epochs = learned_epochs = rule_tasks = learned_tasks = projected = 0
        while not done:
            obs = featurizer(env)
            epochs += 1
            learned = policy.act_greedy(obs)
            st = getattr(policy, "last_stats", None)
            if args.gate == "always_rule":
                use_rule = True
            elif args.gate == "overflow":
                use_rule = int(getattr(st, "n_overflow", 0)) == 0
            else:
                use_rule = False
            if use_rule:
                actions = rule.act(env)
                assert set(actions) == set(obs.ready_tids), "fallback must cover the ready set exactly"
                rule_epochs += 1
                rule_tasks += len(actions)
            else:
                actions = learned
                learned_epochs += 1
                learned_tasks += len(learned)
            _, _, _, done, info = env.step(actions)
            projected += int(info.get("projected_count", 0))

        m = info.get("episode_metrics", {})
        rows.append(
            {
                "episode": e,
                "scenario_seed": scenario_seed,
                **{k: float(m.get(k, 0.0)) for k in ep.BASE_METRICS},
                "decision_epochs": int(epochs),
                "rule_epochs": int(rule_epochs),
                "learned_epochs": int(learned_epochs),
                "rule_tasks": int(rule_tasks),
                "learned_tasks": int(learned_tasks),
                "projected_tasks": int(projected),
            }
        )
        if (e + 1) % 50 == 0:
            print(f"  {e + 1}/{args.episodes} episodes", flush=True)

    keys = list(ep.BASE_METRICS) + [
        "decision_epochs", "rule_epochs", "learned_epochs", "rule_tasks", "learned_tasks", "projected_tasks",
    ]
    summary = {k: ep._stats(r[k] for r in rows) for k in keys}
    metadata = {
        "method": f"hybrid_{args.fallback}",
        "gate": args.gate,
        "fallback": args.fallback,
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_iteration": iteration,
        "training_seed": train_seed,
        "test_seed": int(args.test_seed),
        "episodes": int(args.episodes),
        "device": device,
        "evaluation_config": str(Path(args.config).resolve()) if args.config else "checkpoint_embedded",
    }
    stem = (
        f"hybrid{args.fallback}_{args.gate}_trainseed{train_seed}_iter{iteration:04d}_"
        f"testseed{args.test_seed}_n{args.episodes}"
    )
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"{stem}.jsonl").open("w", encoding="utf-8") as f:
        f.write(json.dumps({"kind": "metadata", **metadata}) + "\n")
        for r in rows:
            f.write(json.dumps({"kind": "episode", **r}) + "\n")
    with (out / f"{stem}_summary.json").open("w", encoding="utf-8") as f:
        json.dump({"metadata": metadata, "summary": summary}, f, indent=2)

    print("== hybrid evaluation complete ==")
    print(f"fallback={args.fallback} gate={args.gate} train seed={train_seed} episodes={args.episodes}")
    for k in ("weighted_cost", "decision_epochs", "rule_epochs", "learned_epochs", "rule_tasks", "learned_tasks"):
        s = summary[k]
        print(f"{k:<28} {s['mean']:.6f}")


if __name__ == "__main__":
    main()
