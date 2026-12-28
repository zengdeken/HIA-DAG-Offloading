"""Decoder / order ablation for the frozen iter0300 checkpoint.

TWO QUESTIONS
-------------
1) ORDER.  The executed joint action is (actor intent) projected onto admission
   capacity in a *fixed* order (slack asc).  That key is not in the loss.  How
   much of the reported cost is produced by the hand-written key?
2) DECODER.  With a fixed sane order, how much does the *learned* scorer
   actually add over a pure myopic score computed from the same 7-D candidate
   features?  If the myopic decoder matches or beats the learned one, the actor
   is decoration and the whole two-stage design is over-built.

Usage:
  python experiments/diag_order.py --checkpoint <iter0300.pt> --episodes 120 \
      --variants default,lpt --decoders learned,myopic,myopic_time
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from envs.featurizer import Featurizer
from envs.mec_dag_env import MecDagEnv
from utils.config_loader import load_config
from utils.runtime import configure_torch
from utils.seed import set_global_seed

from experiments.evaluate_paper import (
    _build_method, _evaluate_episodes, _restore_schedule, _torch_load,
)


def _base(policy, obs):
    nf = obs.node_feat[obs.ready_idx]
    R = len(obs.ready_idx)
    return sorted(range(R), key=lambda r: (float(nf[r, 5]), -float(nf[r, 3]),
                                           int(obs.ready_tids[r])))


def _make(name):
    if name == "default":
        return _base
    if name == "lpt":            # longest processing time first (cycles desc)
        def f(policy, obs):
            nf = obs.node_feat[obs.ready_idx]
            return sorted(range(len(obs.ready_idx)),
                          key=lambda r: (-float(nf[r, 0]), -float(nf[r, 3]),
                                         int(obs.ready_tids[r])))
        return f
    if name == "crit_desc":      # most critical first
        def f(policy, obs):
            nf = obs.node_feat[obs.ready_idx]
            return sorted(range(len(obs.ready_idx)),
                          key=lambda r: (-float(nf[r, 3]), float(nf[r, 5]),
                                         int(obs.ready_tids[r])))
        return f
    if name == "slack_desc":     # least urgent first
        def f(policy, obs):
            nf = obs.node_feat[obs.ready_idx]
            return sorted(range(len(obs.ready_idx)),
                          key=lambda r: (-float(nf[r, 5]), -float(nf[r, 3]),
                                         int(obs.ready_tids[r])))
        return f
    if name == "tid":
        def f(policy, obs):
            return sorted(range(len(obs.ready_idx)),
                          key=lambda r: int(obs.ready_tids[r]))
        return f
    if name.startswith("random"):
        def f(policy, obs):
            idx = list(range(len(obs.ready_idx)))
            random.shuffle(idx)
            return idx
        return f
    raise ValueError(name)


def _make_decoder(name, w_e):
    """Return a replacement for `_joint_row_scores`, or None to keep the learned one.

    The replacement returns `(scores, None)` which is the documented contract of
    the non-v3 branch, so the arbitration loop's audit code handles it unchanged.
    """
    if name in ("learned", "none"):
        return None

    def f(self, obs, ctx, row, intended_action, state):
        cand = self._dynamic_candidate(obs, ctx, row, state)
        total = cand[:, 3]      # normalized total_time
        energy = cand[:, 4]     # normalized energy
        wait = cand[:, 1]       # normalized queue wait (incl. provisional load)
        if name == "myopic":
            s = -(total + w_e * energy)
        elif name == "myopic_time":
            s = -total
        elif name == "myopic_energy":
            s = -energy
        elif name == "myopic_wait":
            s = -(total + wait + w_e * energy)
        elif name in ("actor_only", "actor_first"):
            # pure "did the actor's intent survive the feasibility mask?"
            import torch as _t
            s = _t.zeros_like(total)
            s[int(intended_action)] = 1.0
            return s, None
        elif name == "actor_soft":
            # intent + a weak myopic tie-break among the feasible servers
            s = (-0.1 * total).clone()
            s[int(intended_action)] += 1.0
            return s, None
        else:
            raise ValueError(name)
        return s, None

    return f


def _fix_gate(policy, g):
    """Force the v3 fusion gate to a constant value ``g`` in [gate_min, gate_max].

    gate = gate_min + (gate_max - gate_min) * sigmoid(gate_net(feats))
    so zeroing the last layer weight and setting its bias to logit(r) makes the
    gate constant regardless of the 6 gate features.
    """
    import math
    import torch as _t
    fusion = getattr(policy, "v3_fusion", None)
    if fusion is None:
        print("[gate] policy has no v3_fusion")
        return False
    gmin, gmax = float(fusion.gate_min), float(fusion.gate_max)
    r = (float(g) - gmin) / (gmax - gmin)
    r = float(min(max(r, 1e-4), 1.0 - 1e-4))
    b = math.log(r / (1.0 - r))
    lin = [m for m in fusion.gate_net.modules() if isinstance(m, _t.nn.Linear)][-1]
    with _t.no_grad():
        lin.weight.zero_()
        lin.bias.fill_(b)
    return True


def _install_gate_probe(policy):
    store = []
    fusion = getattr(policy, "v3_fusion", None)
    if fusion is None:
        return store
    orig = type(fusion).forward

    def f(self_, *a, **kw):
        res = orig(self_, *a, **kw)
        meta = res[1] if isinstance(res, tuple) and len(res) > 1 else None
        if isinstance(meta, dict):
            for key in ("gate", "mean_gate"):
                if key in meta:
                    try:
                        v = meta[key]
                        v = v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)
                        store.append(float(np.mean(v)))
                    except Exception:
                        pass
                    break
        return res

    fusion.forward = types.MethodType(f, fusion)
    return store


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--episodes", type=int, default=120)
    p.add_argument("--test-seed", type=int, default=2_000_003)
    p.add_argument("--device", default="auto")
    p.add_argument("--variants", default="default,lpt,crit_desc,slack_desc,tid,random")
    p.add_argument("--decoders", default="learned")
    p.add_argument("--energy-weight", type=float, default=0.35,
                   help="beta of the cost model (envs/reward_model.py), used by myopic decoders")
    p.add_argument("--anchor", type=float, default=None,
                   help="override ia.intention_anchor (e.g. 0 to remove the anchor)")
    p.add_argument("--gates", default="",
                   help="comma list of constant fusion gates, e.g. 0.05,0.25,0.5,0.75,0.95")
    p.add_argument("--probe-gate", action="store_true",
                   help="report the learned gate's mean value")
    p.add_argument("--output", default="outputs/diag_order.json")
    args = p.parse_args()

    import torch

    ckpt = _torch_load(args.checkpoint, "cpu")
    cfg = copy.deepcopy(ckpt.get("config"))
    eval_cfg = copy.deepcopy(cfg)
    eval_cfg["seed"] = int(args.test_seed)
    device = configure_torch(torch, cfg, args.device)
    set_global_seed(args.test_seed)
    iteration = int(ckpt.get("iteration", 0))
    train_seed = int(cfg.get("seed", -1))

    env = MecDagEnv(eval_cfg, seed=args.test_seed)
    env.reset()
    policy = _build_method("learned_ia", env, cfg, train_seed)
    policy.load_state_dict(ckpt["policy_state_dict"], strict=True)
    policy.to_device(device)
    _restore_schedule(policy, cfg, iteration, None)
    policy.eval()
    if args.anchor is not None:
        policy.ia.intention_anchor = float(args.anchor)
        print(f"[override] intention_anchor = {args.anchor}")

    featurizer = Featurizer(cfg)
    decoders = [d.strip() for d in args.decoders.split(",") if d.strip()]
    gates = [float(g) for g in args.gates.split(",") if g.strip()] or [None]
    probe = _install_gate_probe(policy) if args.probe_gate else None
    orig_row_scores = type(policy)._joint_row_scores
    results = {}
    for gate in gates:
        if gate is not None:
            _fix_gate(policy, gate)
            print(f"[gate] fixed at {gate:.3f}", flush=True)
        for dec in decoders:
            fn_dec = _make_decoder(dec, args.energy_weight)
            if fn_dec is None:
                policy._joint_row_scores = types.MethodType(orig_row_scores, policy)
            else:
                policy._joint_row_scores = types.MethodType(fn_dec, policy)
            for name in [v.strip() for v in args.variants.split(",") if v.strip()]:
                fn = _make(name)
                policy._joint_order = types.MethodType(fn, policy)
                eval_env = MecDagEnv(eval_cfg, seed=args.test_seed)
                rows = _evaluate_episodes(eval_env, policy, featurizer, args.episodes)
                agg = {}
                for k in ("weighted_cost", "makespan", "avg_completion_time",
                          "total_energy", "deadline_violation_ratio",
                          "edge_load_balance_cv", "cloud_usage_ratio",
                          "ia_conflict_rate", "ia_rerouted_local", "projected_tasks"):
                    v = np.asarray([r[k] for r in rows], dtype=float)
                    agg[k] = dict(mean=float(v.mean()),
                                  sd=float(v.std(ddof=1)) if v.size > 1 else 0.0)
                if probe is not None:
                    agg["gate_mean"] = dict(
                        mean=float(np.mean(probe)) if probe else float("nan"),
                        sd=float(np.std(probe)) if len(probe) > 1 else 0.0)
                    del probe[:]
                key = f"{dec}|{name}" if gate is None else f"{dec}|{name}|g{gate:.2f}"
                results[key] = agg
                gm = agg.get("gate_mean", {}).get("mean", float("nan"))
                print(f"{key:<24} cost={agg['weighted_cost']['mean']:.4f} "
                      f"+/-{agg['weighted_cost']['sd']:.3f} "
                      f"ms={agg['makespan']['mean']:.3f} "
                      f"E={agg['total_energy']['mean']:.2f} "
                      f"ddl={agg['deadline_violation_ratio']['mean']:.3f} "
                      f"lb={agg['edge_load_balance_cv']['mean']:.3f} "
                      f"reroute_local={agg['ia_rerouted_local']['mean']:.1f} "
                      f"proj={agg['projected_tasks']['mean']:.1f} "
                      f"gate={gm:.3f}", flush=True)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(checkpoint=args.checkpoint, iteration=iteration,
                                   train_seed=train_seed, episodes=args.episodes,
                                   anchor=args.anchor, gates=args.gates,
                                   results=results), indent=2))
    print(f"[written] {out}")


if __name__ == "__main__":
    main()
