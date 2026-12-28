"""Assemble every frozen-protocol summary under outputs/ into one table.

Reads the per-arm *_summary.json files written by experiments/evaluate_paper.py
(test_seed 2000003, 200 episodes, iter0300) and prints a markdown table plus a
per-seed aggregate, so the overnight results can be read at a glance.
"""
import glob
import json
import os
import statistics
import sys

ROOT = "outputs"
KEYS = ["weighted_cost", "makespan", "avg_completion_time", "total_energy",
        "deadline_violation_ratio", "edge_load_balance_cv", "cloud_usage_ratio"]


def num(v):
    if isinstance(v, dict):
        v = v.get("mean", v)
    return float(v) if isinstance(v, (int, float)) else None


def load(path):
    with open(path) as fh:
        return json.load(fh)


def rows():
    out = []
    for path in sorted(glob.glob(os.path.join(ROOT, "**", "*_summary.json"), recursive=True)):
        if "2000003" not in os.path.basename(path):
            continue
        try:
            d = load(path)
        except Exception:
            continue
        if not isinstance(d, dict):
            continue
        rec = {"arm": path.split(os.sep)[1], "file": os.path.basename(path)}
        for k in KEYS:
            rec[k] = num(d.get(k)) if k in d else None
        out.append(rec)
    return out


def fmt(v, nd=4):
    return "-" if v is None else f"{v:.{nd}f}"


def main():
    data = rows()
    if not data:
        print("no summaries found")
        return
    hdr = ["arm", "cost", "makespan", "avg_comp", "energy", "ddl_viol", "lb_cv", "cloud"]
    print("| " + " | ".join(hdr) + " |")
    print("|" + "---|" * len(hdr))
    for r in data:
        print("| " + " | ".join([
            r["arm"], fmt(r["weighted_cost"]), fmt(r["makespan"]),
            fmt(r["avg_completion_time"]), fmt(r["total_energy"], 2),
            fmt(r["deadline_violation_ratio"]), fmt(r["edge_load_balance_cv"]),
            fmt(r["cloud_usage_ratio"], 3)]) + " |")

    groups = {}
    for r in data:
        if r["weighted_cost"] is None:
            continue
        base = r["arm"]
        for suf in ("_seed0", "_seed1", "_seed2", "_seed3", "_seed4"):
            if base.endswith(suf):
                base = base[: -len(suf)]
                break
        groups.setdefault(base, []).append(r["weighted_cost"])
    print()
    print("| group | n | mean | sd | min | max |")
    print("|---|---|---|---|---|---|")
    for k, v in sorted(groups.items()):
        sd = statistics.stdev(v) if len(v) > 1 else 0.0
        print(f"| {k} | {len(v)} | {statistics.mean(v):.4f} | {sd:.4f} | {min(v):.4f} | {max(v):.4f} |")


main()
