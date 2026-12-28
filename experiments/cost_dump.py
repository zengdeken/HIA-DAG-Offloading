"""Record the exact per-app components of the composite cost, and recompute the
headline metric under ANY weight vector without retraining.

WHY
---
`envs/reward_model.py:13-26` defines the paper's headline metric as

    T_k  = app.finish_time - app.arrival_time
    T_hat = T_k / app.ref_time                      # ref = local critical path
    E_hat = total_energy / app.ref_energy
    D_k  = max(0, (T_k - deadline) / deadline)      # = max(0, T_hat/tight - 1)
    LB_k = std(loads) / mean(loads)                 # global CV
    cloud = clip(cloud_usage_ratio, 0, 1)
    C_k  = alpha*T_hat + beta*E_hat + lambda_ddl*D_k + eta*LB_k + kappa*cloud
    weighted_cost = mean over apps of C_k, then mean over episodes

None of the reported columns (makespan, p90, max_app_cost, task-level
deadline_violation_ratio) is in C_k.  So two questions can be answered offline,
with NO retraining, from one recorded rollout:

  1. SENSITIVITY.  Does the ranking survive a change of beta / eta / kappa /
     lambda_ddl?  (A reviewer's first question about a hand-weighted sum.)
  2. TAIL.  What happens if makespan is added to the objective
     (lambda_ms * makespan / ref)?  This is the P0 fix: the metric currently
     does not contain the quantity the main table leads with.

The recorder monkeypatches `envs.mec_dag_env.app_cost_and_reward`, which the env
imported by name (`from .reward_model import ...`), so every method that runs
through `MecDagEnv` is captured identically -- learned policies, DTODRL and the
rule baselines alike.

USAGE
-----
  # 1) dump components while running the frozen protocol
  python experiments/evaluate_paper.py ... --dump-components outputs/dump_armP_s0.json
  python experiments/eval_dtodrl.py   ... --dump-components outputs/dump_dtodrl_s0.json

  # 2) sweep one weight axis, comparing every dump
  python experiments/cost_dump.py --dump armP_s0=outputs/dump_armP_s0.json \
      --dump dtodrl_s0=outputs/dump_dtodrl_s0.json \
      --axis lambda_ms=0,0.1,0.25,0.5,1.0

  # 3) paired test on the frozen weights (P1)
  python experiments/cost_dump.py --dump armP_s0=... --dump dtodrl_s0=... --compare
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

DEFAULT_WEIGHTS = dict(alpha=1.0, beta=0.35, lambda_ddl=1.0, eta=0.20,
                       kappa_cloud=0.06, lambda_ms=0.0)

# --------------------------------------------------------------------------
# recorder
# --------------------------------------------------------------------------

_RECORDS: list = []


def install_recorder():
    """Patch the env's cost function so every per-app component is kept.

    Returns the shared record list; each entry is one app:
    {T_hat, E_hat, D_k, LB_k, cloud, T_k}
    """
    import envs.mec_dag_env as env_mod

    if getattr(env_mod, "_cost_dump_installed", False):
        return _RECORDS

    orig = env_mod.app_cost_and_reward

    def patched(app, total_energy, resource_loads, rw_cfg, cloud_usage_ratio=0.0):
        C, R, comps = orig(app, total_energy, resource_loads, rw_cfg,
                           cloud_usage_ratio=cloud_usage_ratio)
        T_k, T_hat, E_hat, D_k, LB_k, cloud_term = comps
        _RECORDS.append(dict(app_id=int(getattr(app, "app_id", -1)),
                             T_k=float(T_k), T_hat=float(T_hat),
                             E_hat=float(E_hat), D_k=float(D_k),
                             LB_k=float(LB_k), cloud=float(cloud_term)))
        return C, R, comps

    env_mod.app_cost_and_reward = patched
    env_mod._cost_dump_installed = True
    return _RECORDS


def save_dump(path, records, rows, env, bounds=None):
    """Write per-episode components + the reported metrics to JSON.

    `bounds` are the record-list lengths at each episode boundary; when absent,
    apps are split evenly (every instance has the same number of apps).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    apps = list(getattr(env, "apps", []))
    ref = sum(float(getattr(a, "ref_time", 0.0)) for a in apps) / max(len(apps), 1)

    if bounds is None:
        n = len(rows)
        per = len(records) // max(n, 1)
        bounds = [i * per for i in range(n + 1)]

    episodes = []
    for i, row in enumerate(rows):
        chunk = records[bounds[i]:bounds[i + 1]]
        episodes.append(dict(
            ep=int(row.get("episode", i)),
            makespan=float(row.get("makespan", 0.0)),
            avg_completion_time=float(row.get("avg_completion_time", 0.0)),
            deadline_violation_ratio=float(row.get("deadline_violation_ratio", 0.0)),
            total_energy=float(row.get("total_energy", 0.0)),
            cloud_usage_ratio=float(row.get("cloud_usage_ratio", 0.0)),
            edge_load_balance_cv=float(row.get("edge_load_balance_cv", 0.0)),
            reported_weighted_cost=float(row.get("weighted_cost", 0.0)),
            ref=ref,
            apps=[{k: float(v) for k, v in rec.items()} for rec in chunk],
        ))

    path.write_text(json.dumps(dict(n_episodes=len(episodes), ref=ref,
                                    episodes=episodes), indent=1), encoding="utf-8")
    return path


# --------------------------------------------------------------------------
# recompute
# --------------------------------------------------------------------------

def episode_cost(ep, w):
    apps = ep["apps"]
    if not apps:
        return 0.0
    total = 0.0
    for a in apps:
        total += (w["alpha"] * a["T_hat"] + w["beta"] * a["E_hat"]
                  + w["lambda_ddl"] * a["D_k"] + w["eta"] * a["LB_k"]
                  + w["kappa_cloud"] * a["cloud"])
    c = total / len(apps)
    if w.get("lambda_ms"):
        c += w["lambda_ms"] * ep["makespan"] / max(ep["ref"], 1e-9)
    return c


def costs(dump, w):
    return [episode_cost(ep, w) for ep in dump["episodes"]]


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def sd(xs):
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5


def paired_test(a, b, iters=20000, seed=0):
    """Paired bootstrap on mean(a_i - b_i): CI, win rate, two-sided p.

    Both lists must be aligned on the SAME scenario stream, which they are:
    every method runs scenario_seed = env.seed + 10000*ep.
    """
    n = min(len(a), len(b))
    d = [a[i] - b[i] for i in range(n)]
    md = mean(d)
    rng = random.Random(seed)
    boot = []
    for _ in range(iters):
        s = sum(d[rng.randrange(n)] for _ in range(n)) / n
        boot.append(s)
    boot.sort()
    lo = boot[int(0.025 * iters)]
    hi = boot[int(0.975 * iters) - 1]
    wins = sum(1 for x in d if x < 0)
    # two-sided bootstrap p: how often the resampled mean crosses zero
    neg = sum(1 for x in boot if x <= 0)
    p = 2.0 * min(neg, iters - neg) / iters
    return dict(n=n, mean_diff=md, ci95=(lo, hi), p_value=min(p, 1.0),
                win_rate=wins / n)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _parse_axis(spec):
    name, _, vals = spec.partition("=")
    name = name.strip()
    if name not in DEFAULT_WEIGHTS:
        raise SystemExit(f"unknown axis {name!r}; choose from {list(DEFAULT_WEIGHTS)}")
    values = [float(v) for v in vals.split(",") if v.strip()]
    return name, values


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dump", action="append", default=[],
                   help="name=path, repeatable")
    p.add_argument("--axis", action="append", default=[],
                   help="weight=value,value,... (repeatable); default: all four knobs")
    p.add_argument("--compare", action="store_true",
                   help="paired bootstrap of every method against the last dump, at default weights")
    p.add_argument("--json-out", default=None)
    args = p.parse_args()

    dumps = {}
    for spec in args.dump:
        name, _, path = spec.partition("=")
        dumps[name] = json.loads(Path(path).read_text(encoding="utf-8"))
    if not dumps:
        raise SystemExit("no --dump given")

    axes = [_parse_axis(a) for a in args.axis] or [
        ("beta", [0.10, 0.20, 0.35, 0.50, 0.80]),
        ("kappa_cloud", [0.02, 0.06, 0.15, 0.30]),
        ("eta", [0.0, 0.10, 0.20, 0.40]),
        ("lambda_ddl", [0.0, 0.5, 1.0, 2.0]),
        ("lambda_ms", [0.0, 0.10, 0.25, 0.50, 1.00]),
    ]

    payload = {}
    for name, values in axes:
        print(f"\n### sweep {name}  (others at {DEFAULT_WEIGHTS})")
        hdr = f"{name:>12s} | " + " | ".join(f"{k:>18s}" for k in dumps)
        print(hdr)
        print("-" * len(hdr))
        rows_out = []
        for v in values:
            w = dict(DEFAULT_WEIGHTS)
            w[name] = v
            cells = []
            for k, d in dumps.items():
                cs = costs(d, w)
                cells.append(f"{mean(cs):9.4f} 卤{sd(cs):.4f}")
                payload.setdefault(k, {}).setdefault(name, {})[repr(v)] = dict(
                    mean=mean(cs), sd=sd(cs))
            print(f"{v:12.3f} | " + " | ".join(f"{c:>18s}" for c in cells))
            rows_out.append((v, cells))

    # reference: what the frozen protocol reports
    print("\n### frozen weights, every dump")
    for k, d in dumps.items():
        cs = costs(d, DEFAULT_WEIGHTS)
        ms = mean([ep["makespan"] for ep in d["episodes"]])
        print(f"  {k:<18s} cost={mean(cs):.4f} 卤{sd(cs):.4f}   makespan={ms:.4f}   "
              f"n={len(cs)}")

    if args.compare and len(dumps) >= 2:
        names = list(dumps)
        base = names[-1]
        print(f"\n### paired bootstrap vs {base}  (default weights, same 200 scenarios)")
        cb = costs(dumps[base], DEFAULT_WEIGHTS)
        for k in names[:-1]:
            r = paired_test(costs(dumps[k], DEFAULT_WEIGHTS), cb)
            print(f"  {k} - {base}: {r['mean_diff']:+.4f} "
                  f"CI95 [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] "
                  f"p={r['p_value']:.4f} win={r['win_rate']*100:.1f}%")
            payload.setdefault(k, {})["paired_vs_" + base] = r

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n[written] {args.json_out}")


if __name__ == "__main__":
    main()
