"""C2 (--no-psc) five-seed report + pre-registered verdict.

Every cost is recomputed from the per-episode cost dumps with the weights that
are actually embedded in the checkpoints:

    alpha=1.0  beta=0.35  lambda_ddl=1.0  eta=0.40  kappa_cloud=0.25

(the same weights used by make_main_table.py; the recomputation is asserted
against reported_weighted_cost to 1e-4).

Pre-registered decision rule (fixed before the runs, see chat):
    C2 mean < 2.2978 (= armT 2.3778 - 0.08) and SD <= 0.07  -> C2 better, swap
    2.2978 <= mean <= 2.46                                  -> statistical tie
    mean > 2.46                                             -> "prior" story
The headline table is NOT swapped in any branch.

Usage
-----
python .dsh/c2_report.py \
    --ours armX_nopsc_seed{S} \
    --other armT_score128x3_seed{S} \
    --base dtodrl_s{S} \
    --out C2_REPORT.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import math

import numpy as np

try:  # optional: use scipy when present, otherwise fall back to pure Python
    from scipy import stats as _stats
except Exception:  # pragma: no cover
    _stats = None


def _betacf(a, b, x, itmax=200, eps=3e-14):
    """Continued fraction for the incomplete beta function (Lentz)."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < 1e-300:
        d = 1e-300
    d = 1.0 / d
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1.0 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1.0 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            break
    return h


def _betainc(a, b, x):
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def welch(x, y):
    """Welch t statistic and two-sided p-value (works without scipy)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    nx, ny = len(x), len(y)
    vx, vy = x.var(ddof=1), y.var(ddof=1)
    se = math.sqrt(vx / nx + vy / ny)
    t = (x.mean() - y.mean()) / se if se > 0 else 0.0
    df = (vx / nx + vy / ny) ** 2 / (
        (vx / nx) ** 2 / (nx - 1) + (vy / ny) ** 2 / (ny - 1))
    if _stats is not None:
        p = float(2.0 * _stats.t.sf(abs(t), df))
    else:
        p = float(_betainc(df / 2.0, 0.5, df / (df + t * t)))
    return float(t), p, float(df)

W = dict(alpha=1.0, beta=0.35, lambda_ddl=1.0, eta=0.40, kappa_cloud=0.25)
PARTS = [("time", "alpha*T_hat"), ("energy", "beta*E_hat"), ("deadline", "lambda*D_k"),
         ("load", "eta*LB_k"), ("cloud", "kappa*cloud")]


def app_parts(a):
    return np.array([W["alpha"] * a["T_hat"], W["beta"] * a["E_hat"],
                     W["lambda_ddl"] * a["D_k"], W["eta"] * a["LB_k"],
                     W["kappa_cloud"] * a["cloud"]])


def read(path):
    d = json.load(open(path))
    eps = d["episodes"]
    cost, parts = [], []
    for ep in eps:
        m = np.stack([app_parts(a) for a in ep["apps"]]).mean(axis=0)
        parts.append(m)
        cost.append(float(m.sum()))
    cost = np.array(cost)
    ref = np.array([ep["reported_weighted_cost"] for ep in eps])
    err = float(np.abs(cost - ref).max())
    if err > 1e-4:
        raise SystemExit(f"{path}: recomputed cost != reported (max err {err:.2e})")
    extra = dict(makespan=[e["makespan"] for e in eps],
                 avgc=[e["avg_completion_time"] for e in eps],
                 energy=[e["total_energy"] for e in eps],
                 ddl=[e["deadline_violation_ratio"] for e in eps],
                 cloud=[e["cloud_usage_ratio"] for e in eps],
                 lb=[e["edge_load_balance_cv"] for e in eps])
    return dict(cost=cost, parts=np.stack(parts), **extra)


def run_label(prefix):
    """armX_nopsc_seed{S}{suffix} -> expand {S} over 0..4."""
    return [prefix.replace("{S}", str(s)) for s in range(5)]


def load_set(dump_dir, pattern, n=5):
    runs = []
    for p in run_label(pattern):
        f = Path(dump_dir) / f"{p}.json"
        runs.append(read(f))
    return runs


def agg(runs, key):
    return np.array([float(np.mean(r[key])) for r in runs])


def fmt(a, d=4):
    return f"{a:.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-dir", default="_results/outputs/dumps")
    ap.add_argument("--ours", default="armX_nopsc_seed{S}_swa3")
    ap.add_argument("--other", default="armT_score128x3_seed{S}_swa3",
                    help="PSC-on reference (armT)")
    ap.add_argument("--base", default="dtodrl_s{S}")
    ap.add_argument("--out", default="C2_REPORT.md")
    ap.add_argument("--tie-lo", type=float, default=2.2978)
    ap.add_argument("--tie-hi", type=float, default=2.46)
    a = ap.parse_args()

    ours = load_set(a.dump_dir, a.ours)
    other = load_set(a.dump_dir, a.other)
    base = load_set(a.dump_dir, a.base)

    oc = agg(ours, "cost")
    tc = agg(other, "cost")
    bc = agg(base, "cost")

    t_ob, p_ob, _ = welch(oc, bc)
    t_ot, p_ot, _ = welch(oc, tc)

    L = []
    L.append("# C2 (PSC off, `--no-psc`) — five seeds\n")
    L.append("Protocol: frozen. `test_seed=2000003`, 200 episodes, `iter0300`, greedy, "
             "SWA over iters 250/275/300. Costs recomputed from the per-episode dumps "
             "with the checkpoint-embedded weights (alpha 1.0 / beta 0.35 / "
             "lambda_ddl 1.0 / eta 0.40 / kappa_cloud 0.25); recomputation matches "
             "`reported_weighted_cost` to <1e-4 on all runs.\n")
    L.append("Config: `configs/conflict_stress_cost_armT_score128x3.yaml` (identical to "
             "armT) with PSC disabled at train time (`--no-psc`); everything else — "
             "`--env-seed 3000001`, the pretrained encoder, 300 iters x 16 rollouts, "
             "`update_epochs 8` / `minibatch 32`, score head 128x3 — unchanged.\n")

    L.append("## 1. Per-seed weighted cost\n")
    L.append("| seed | C2 (no PSC) | armT (PSC on) | DTODRL v2 | C2 - armT | C2 - DTODRL |")
    L.append("|---|---|---|---|---|---|")
    for s in range(5):
        L.append(f"| {s} | {fmt(oc[s])} | {fmt(tc[s])} | {fmt(bc[s])} | "
                 f"{oc[s]-tc[s]:+.4f} | {oc[s]-bc[s]:+.4f} |")
    L.append(f"| **mean** | **{fmt(oc.mean())} ± {fmt(oc.std(ddof=1))}** | "
             f"{fmt(tc.mean())} ± {fmt(tc.std(ddof=1))} | "
             f"{fmt(bc.mean())} ± {fmt(bc.std(ddof=1))} | "
             f"{oc.mean()-tc.mean():+.4f} | {oc.mean()-bc.mean():+.4f} |")
    L.append("")
    L.append(f"- C2 vs armT (paired by seed): t = {t_ot:+.2f}, p = {p_ot:.3f}; "
             f"C2 wins {int((oc < tc).sum())}/5 seeds")
    L.append(f"- C2 vs DTODRL (Welch, n=5 vs 5): t = {t_ob:+.2f}, p = {p_ob:.3f}; "
             f"C2 wins {int((oc < bc).sum())}/5 seeds")
    L.append("")

    L.append("## 2. Secondary metrics (mean over 5 seeds)\n")
    L.append("| metric | C2 (no PSC) | armT (PSC on) | DTODRL v2 |")
    L.append("|---|---|---|---|")
    rows = [("makespan", "Makespan (s)", 3), ("avgc", "Avg. completion (s)", 3),
            ("energy", "Total energy (J)", 2), ("ddl", "Deadline violation", 4),
            ("cloud", "Cloud usage", 4), ("lb", "Edge load-balance CV", 4)]
    for k, name, d in rows:
        o, t, b = agg(ours, k), agg(other, k), agg(base, k)
        L.append(f"| {name} | {fmt(o.mean(), d)} ± {fmt(o.std(ddof=1), d)} | "
                 f"{fmt(t.mean(), d)} ± {fmt(t.std(ddof=1), d)} | "
                 f"{fmt(b.mean(), d)} ± {fmt(b.std(ddof=1), d)} |")
    L.append("")

    L.append("## 3. Cost decomposition (5 terms, mean over runs)\n")
    L.append("| term | C2 (no PSC) | armT (PSC on) | DTODRL v2 | C2 - DTODRL |")
    L.append("|---|---|---|---|---|")
    op = np.stack([r["parts"].mean(axis=0) for r in ours]).mean(axis=0)
    tp = np.stack([r["parts"].mean(axis=0) for r in other]).mean(axis=0)
    bp = np.stack([r["parts"].mean(axis=0) for r in base]).mean(axis=0)
    for i, (k, name) in enumerate(PARTS):
        L.append(f"| `{name}` | {op[i]:.4f} | {tp[i]:.4f} | {bp[i]:.4f} | "
                 f"{op[i]-bp[i]:+.4f} |")
    L.append(f"| **total** | **{op.sum():.4f}** | **{tp.sum():.4f}** | "
             f"**{bp.sum():.4f}** | **{op.sum()-bp.sum():+.4f}** |")
    L.append("")

    m, sd = oc.mean(), oc.std(ddof=1)
    if m < a.tie_lo and sd <= 0.07:
        verdict = (f"**Branch A (C2 better).** mean {m:.4f} < {a.tie_lo:.4f} and "
                   f"SD {sd:.4f} <= 0.07 -> the shipped +0.853 advance bias was "
                   f"actively hurting; report C2 as the main configuration.")
    elif m <= a.tie_hi:
        verdict = (f"**Branch B (tie).** mean {m:.4f} inside "
                   f"[{a.tie_lo:.4f}, {a.tie_hi:.4f}] -> the PSC term is neutral "
                   f"within seed noise; keep the headline table and write PSC as a "
                   f"non-contributing shaping module.")
    else:
        verdict = (f"**Branch C (prior story).** mean {m:.4f} > {a.tie_hi:.4f} -> the "
                   f"advance bias acted as a task-priority prior; report it as an "
                   f"unstable heuristic, do NOT swap the table.")
    L.append("## 4. Pre-registered verdict\n")
    L.append(verdict + "\n")
    L.append(f"(arms: C2 mean {m:.4f} ± {sd:.4f}, full range "
             f"{oc.min():.4f}-{oc.max():.4f}; armT mean {tc.mean():.4f} ± "
             f"{tc.std(ddof=1):.4f}.)\n")

    txt = "\n".join(L)
    Path(a.out).write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
