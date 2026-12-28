"""P0 analysis: recompute the primary metric from per-app cost dumps under
alternative weight vectors, and run paired bootstrap tests between two methods.

No retraining needed: every episode dump stores per-app (T_hat, E_hat, D_k, LB_k,
cloud) so any weight vector can be scored offline.

Usage:
  python experiments/p0_analysis.py \
    --ours outputs/dumps/armP_s0_swa3.json outputs/dumps/armP_s1_swa3.json \
    --base outputs/dumps/dtodrl_s0.json ... \
    --out p0_report
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

DEFAULT_W = dict(alpha=1.0, beta=0.35, lambda_ddl=1.0, eta=0.20,
                 kappa_cloud=0.06, lambda_ms=0.0)


def load_dump(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def ep_cost(ep, w):
    apps = ep.get("apps") or []
    ref = float(ep.get("ref") or 0.0)
    if ref <= 0:
        ref = max(float(ep.get("makespan") or 1.0), 1e-9)
    if not apps:
        return None
    acc = 0.0
    for a in apps:
        acc += (w["alpha"] * a["T_hat"]
                + w["beta"] * a["E_hat"]
                + w["lambda_ddl"] * a["D_k"]
                + w["eta"] * a["LB_k"]
                + w["kappa_cloud"] * a["cloud"])
    c = acc / len(apps)
    c += w["lambda_ms"] * float(ep["makespan"]) / ref
    return c


def series(dumps, w):
    """Per-episode-index mean cost across all seed dumps (paired by scenario)."""
    acc = {}
    for d in dumps:
        for i, ep in enumerate(d["episodes"]):
            key = int(ep.get("ep", i))
            v = ep_cost(ep, w)
            if v is not None:
                acc.setdefault(key, []).append(v)
    return {k: sum(v) / len(v) for k, v in acc.items()}


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def sd(xs):
    xs = list(xs)
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5


def paired_bootstrap(a, b, iters=20000, seed=0):
    """a, b: dict ep->cost over the same episode keys."""
    keys = sorted(set(a) & set(b))
    if not keys:
        return dict(n=0)
    diffs = [a[k] - b[k] for k in keys]          # positive => b better
    rng = random.Random(seed)
    n = len(diffs)
    boots = []
    for _ in range(iters):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boots.append(s / n)
    boots.sort()
    lo = boots[int(0.025 * iters)]
    hi = boots[int(0.975 * iters) - 1]
    obs = mean(diffs)
    # two-sided bootstrap p-value against 0
    le = sum(1 for x in boots if x <= 0.0) / iters
    ge = sum(1 for x in boots if x >= 0.0) / iters
    p = min(1.0, 2.0 * min(le, ge))
    win = sum(1 for d in diffs if d > 0) / n
    return dict(n=n, mean_diff=obs, ci95=(lo, hi), p_value=p, win_rate=win,
                wins=sum(1 for d in diffs if d > 0))


AXES = {
    "lambda_ms": [0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0],
    "beta": [0.15, 0.35, 0.8],
    "kappa_cloud": [0.02, 0.06, 0.2],
    "eta": [0.0, 0.2, 0.5],
    "lambda_ddl": [0.5, 1.0, 2.0],
}


def fmt(x, nd=4):
    return f"{x:.{nd}f}"


def ep_cost_sum(comp, w):
    return (comp["alpha*T_hat"] + comp["beta*E_hat"] + comp["lambda_ddl*D_k"]
            + comp["eta*LB_k"] + comp["kappa_cloud*cloud"]
            + w["lambda_ms"] * comp["mean_makespan"] / max(comp.get("_ref", 1.0), 1e-9))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", nargs="+", required=True)
    ap.add_argument("--base", nargs="+", required=True)
    ap.add_argument("--out", default="p0_report")
    ap.add_argument("--iters", type=int, default=20000)
    args = ap.parse_args()

    ours_d = [load_dump(p) for p in args.ours]
    base_d = [load_dump(p) for p in args.base]
    md = []
    md.append("# P0 report: tail-aware objective + weight sensitivity\n")
    md.append(f"ours files: {len(ours_d)}  base files: {len(base_d)}\n")

    md.append("## 1. Weight sensitivity (paired bootstrap, ours - base)\n")
    md.append("| axis | value | ours mean | ours sd | base mean | base sd | diff | ci95 | p | win_rate |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    for axis, values in AXES.items():
        for v in values:
            w = dict(DEFAULT_W)
            w[axis] = v
            a = series(ours_d, w)
            b = series(base_d, w)
            m_ours, s_ours = mean(a.values()), sd(a.values())
            m_base, s_base = mean(b.values()), sd(b.values())
            st = paired_bootstrap(a, b, iters=args.iters)
            md.append("| {} | {} | {} | {} | {} | {} | {} | [{}, {}] | {} | {} |".format(
                axis, v, fmt(m_ours), fmt(s_ours), fmt(m_base), fmt(s_base),
                fmt(st["mean_diff"]), fmt(st["ci95"][0]), fmt(st["ci95"][1]),
                fmt(st["p_value"]), fmt(st["win_rate"], 3)))
    md.append("")

    md.append("## 2. Metric coverage at default weights\n")
    w = dict(DEFAULT_W)
    a = series(ours_d, w)
    b = series(base_d, w)
    st = paired_bootstrap(a, b, iters=args.iters)
    md.append(f"default lambda_ms=0: ours {fmt(mean(a.values()))} vs base "
              f"{fmt(mean(b.values()))}, diff {fmt(st['mean_diff'])} "
              f"p={fmt(st['p_value'])} win_rate={fmt(st['win_rate'],3)} n={st['n']}\n")

    md.append("## 3. Component decomposition of the cost gap\n")
    md.append("Every row is the per-app mean of one term of C_k, averaged over all "
              "episodes and seeds. `diff` is ours - base, so positive means base is better.\n")
    comps = ["alpha*T_hat", "beta*E_hat", "lambda_ddl*D_k", "eta*LB_k",
             "kappa_cloud*cloud", "mean_makespan", "mean_avgc", "ddl_task"]
    md.append("| component | ours | base | diff | diff/total |")
    md.append("|---|---|---|---|---|")

    def comp_series(dumps):
        acc = {}
        for d in dumps:
            for i, ep in enumerate(d["episodes"]):
                key = int(ep.get("ep", i))
                apps = ep.get("apps") or []
                if not apps:
                    continue
                n = len(apps)
                row = {
                    "alpha*T_hat": w["alpha"] * sum(a["T_hat"] for a in apps) / n,
                    "beta*E_hat": w["beta"] * sum(a["E_hat"] for a in apps) / n,
                    "lambda_ddl*D_k": w["lambda_ddl"] * sum(a["D_k"] for a in apps) / n,
                    "eta*LB_k": w["eta"] * sum(a["LB_k"] for a in apps) / n,
                    "kappa_cloud*cloud": w["kappa_cloud"] * sum(a["cloud"] for a in apps) / n,
                    "mean_makespan": float(ep["makespan"]),
                    "mean_avgc": float(ep.get("avg_completion_time") or 0.0),
                    "ddl_task": float(ep.get("deadline_violation_ratio") or 0.0),
                    "_ref": float(ep.get("ref") or 1.0),
                }
                acc.setdefault(key, []).append(row)
        out = {}
        for k, rows in acc.items():
            out[k] = {c: sum(r[c] for r in rows) / len(rows) for c in comps}
        return out

    ca = comp_series(ours_d)
    cb = comp_series(base_d)
    keys = sorted(set(ca) & set(cb))
    total_diff = sum(ep_cost_sum(ca[k], w) - ep_cost_sum(cb[k], w) for k in keys) / max(len(keys), 1)
    for c in comps:
        va = sum(ca[k][c] for k in keys) / max(len(keys), 1)
        vb = sum(cb[k][c] for k in keys) / max(len(keys), 1)
        d = va - vb
        share = d / total_diff if abs(total_diff) > 1e-12 else 0.0
        md.append(f"| {c} | {fmt(va)} | {fmt(vb)} | {fmt(d)} | {share*100:.1f}% |")
    md.append("")

    text = "\n".join(md)
    Path(args.out + ".md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
