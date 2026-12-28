#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Cloud-sensitivity sweep report: HIA vs DTODRL across 9 cloud configs.

Per cell: per-seed means, run-level Welch t (same test as the main table),
seed win rate, plus cloud_usage / makespan / energy / deadline sub-metrics and
rule baselines for context. Also paired-across-cells trend lines.
"""
import glob
import json
import math
import os
import sys

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

OUT = "outputs/cloud_sweep"
CELLS = [(p, w) for p in (2, 4, 8) for w in (1, 2, 4)]


def load_runs(method, cell):
    """Per-seed episode cost arrays for one (method, cell)."""
    runs = []
    for s in range(5):
        d = os.path.join(OUT, "eval", f"{method}_{cell}_s{s}")
        fs = glob.glob(os.path.join(d, "*_summary.json"))
        if not fs:
            return None
        summ = json.load(open(fs[0]))
        if "summary" in summ:            # HIA layout: {metadata, summary}
            summ = summ["summary"]
        js = glob.glob(os.path.join(d, "*.jsonl"))[0]
        eps = [json.loads(l) for l in open(js)
               if json.loads(l).get("kind", "episode") == "episode"]
        runs.append({
            "cost": summ["weighted_cost"]["mean"],
            "sd": summ["weighted_cost"]["sd"],
            "episodes": [e["weighted_cost"] for e in eps],
            "cloud": summ["cloud_usage_ratio"]["mean"],
            "makespan": summ["makespan"]["mean"],
            "energy": summ["total_energy"]["mean"],
            "dvr": summ["deadline_violation_ratio"]["mean"],
            "proj": summ.get("projection_task_rate", {}).get("mean"),
        })
    return runs


def load_rule(cell, policy):
    d = os.path.join(OUT, "eval", f"rule_{policy}_{cell}")
    fs = glob.glob(os.path.join(d, "rule_*_summary.json"))
    if not fs:
        return None
    s = json.load(open(fs[0]))["summary"]
    return {"cost": s["weighted_cost"]["mean"], "cloud": s["cloud_usage_ratio"]["mean"],
            "makespan": s["makespan"]["mean"], "energy": s["total_energy"]["mean"]}


def welch(a, b):
    """Run-level Welch t and rough two-sided p (normal approx, df by Welch-Satterthwaite)."""
    n1, n2 = len(a), len(b)
    m1, m2 = sum(a) / n1, sum(b) / n2
    v1 = sum((x - m1) ** 2 for x in a) / (n1 - 1)
    v2 = sum((x - m2) ** 2 for x in b) / (n2 - 1)
    se = math.sqrt(v1 / n1 + v2 / n2)
    if se == 0:
        return 0.0, 1.0
    t = (m1 - m2) / se
    df = (v1 / n1 + v2 / n2) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
    try:
        from math import lgamma
        # two-sided p from t and df via incomplete beta would need scipy; use
        # the survival function of the t distribution via math only:
        # p = 2 * sf(|t|, df). For df>=4 the normal approximation is within
        # ~0.01 absolute; we report t and a significance threshold instead.
        p = float("nan")
    except Exception:
        p = float("nan")
    return t, p


def t_p(t, df):
    """Two-sided p for Student t via the regularized incomplete beta (no scipy)."""
    def betacf(a, b, x):
        MAXIT, EPS, FPMIN = 200, 3e-12, 1e-300
        qab, qap, qam = a + b, a + 1.0, a - 1.0
        c, d = 1.0, 1.0 - qab * x / qap
        if abs(d) < FPMIN:
            d = FPMIN
        d = 1.0 / d
        h = d
        for m in range(1, MAXIT + 1):
            m2 = 2 * m
            aa = m * (b - m) * x / ((qam + m2) * (a + m2))
            d = 1.0 + aa * d
            if abs(d) < FPMIN:
                d = FPMIN
            c = 1.0 + aa / c
            if abs(c) < FPMIN:
                c = FPMIN
            d = 1.0 / d
            h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1.0 + aa * d
            if abs(d) < FPMIN:
                d = FPMIN
            c = 1.0 + aa / c
            if abs(c) < FPMIN:
                c = FPMIN
            d = 1.0 / d
            del_ = d * c
            h *= del_
            if abs(del_ - 1.0) < EPS:
                break
        return h

    def ibeta(a, b, x):
        if x <= 0:
            return 0.0
        if x >= 1:
            return 1.0
        lgamma = math.lgamma
        bt = math.exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a * math.log(x) + b * math.log(1 - x))
        if x < (a + 1) / (a + b + 2):
            return bt * betacf(a, b, x) / a
        return 1.0 - bt * betacf(b, a, 1 - x) / b

    x = df / (df + t * t)
    return ibeta(df / 2, 0.5, x)


def fmt_p(p):
    if p != p:
        return "?"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def main():
    print("=" * 96)
    print("CLOUD SENSITIVITY SWEEP -- HIA (armT swa3) vs DTODRL v2 (iter0300)")
    print("protocol: 200 episodes, test_seed 2000003, greedy; 5 training seeds each")
    print("cells: parallelism x wan_bw (training env = p2_w1)")
    print("=" * 96)
    hdr = ("%-9s %-18s %-18s %-8s %-7s %-6s | %-7s %-7s %-7s %-7s")
    print(hdr % ("cell", "HIA cost", "DTODRL cost", "delta", "p", "win", "HIA_cld", "DT_cld", "HIA_ms", "DT_ms"))
    print("-" * 96)
    rows_all = []
    for p, w in CELLS:
        cell = f"p{p}_w{w}"
        hia = load_runs("hia", cell)
        dt = load_runs("dtodrl", cell)
        if not hia or not dt:
            print(f"%-9s  (incomplete: hia={bool(hia)} dtodrl={bool(dt)})" % cell)
            continue
        hc = [r["cost"] for r in hia]
        dc = [r["cost"] for r in dt]
        delta = sum(hc) / 5 - sum(dc) / 5
        t, df = welch(dc, hc)  # t>0 => DTODRL worse
        # Welch df
        n1 = n2 = 5
        m1, m2 = sum(dc) / n1, sum(hc) / n2
        v1 = sum((x - m1) ** 2 for x in dc) / (n1 - 1)
        v2 = sum((x - m2) ** 2 for x in hc) / (n2 - 1)
        dfw = (v1 / n1 + v2 / n2) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
        pval = t_p(abs(t), dfw)
        win = sum(1 for a, b in zip(hc, dc) if a < b)
        print("%-9s %-18s %-18s %-8s %-7s %-6s | %-7.3f %-7.3f %-7.3f %-7.3f" % (
            cell,
            "%.4f+-%.4f" % (sum(hc) / 5, sum(math.sqrt((r["sd"] ** 2)) for r in hia) / 5),
            "%.4f+-%.4f" % (sum(dc) / 5, sum(math.sqrt((r["sd"] ** 2)) for r in dt) / 5),
            "%+.4f" % delta, fmt_p(pval), f"{win}/5",
            sum(r["cloud"] for r in hia) / 5, sum(r["cloud"] for r in dt) / 5,
            sum(r["makespan"] for r in hia) / 5, sum(r["makespan"] for r in dt) / 5))
        rows_all.append((cell, delta, pval, win))
    print()
    print("rule baselines (1 run, greedy): cost / cloud_usage")
    for p, w in CELLS:
        cell = f"p{p}_w{w}"
        parts = []
        for pol in ("cloud_only", "heft", "cpop"):
            r = load_rule(cell, pol)
            parts.append("%s %.4f/%.3f" % (pol, r["cost"], r["cloud"]) if r else pol + " n/a")
        print("  %-9s %s" % (cell, "  ".join(parts)))

    print()
    print("per-seed detail (weighted_cost):")
    for p, w in CELLS:
        cell = f"p{p}_w{w}"
        hia = load_runs("hia", cell)
        dt = load_runs("dtodrl", cell)
        if not hia or not dt:
            continue
        print("  %-9s HIA   " % cell, " ".join("%.4f" % r["cost"] for r in hia))
        print("  %-9s DTODRL" % cell, " ".join("%.4f" % r["cost"] for r in dt))

    # significance summary
    print()
    n_sig = sum(1 for _, d, pv, _ in rows_all if pv < 0.05 and d < 0)
    n_cells = len(rows_all)
    print("summary: HIA < DTODRL in %d/%d cells; significant (p<0.05) in %d" % (
        sum(1 for _, d, _, _ in rows_all if d < 0), n_cells, n_sig))


if __name__ == "__main__":
    main()
