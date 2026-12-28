#!/usr/bin/env python3
"""
paper_figures_all.py

Reusable publication-figure generator for HIA-PSC-MARL style experiments.

Supported figure types:
  convergence  : JSONL runs -> mean curve + uncertainty band
  sweep        : CSV long format -> method curves over ordered stress/OOD levels
  ablation     : CSV long format -> point estimate + error bar + raw seed points
  paired       : CSV -> paired seed lines (e.g., Learned IA vs Full)
  sensitivity  : CSV -> point-line sensitivity curve (e.g., lambda)
  ecdf         : CSV -> empirical CDF by method

All figures are saved as vector PDF and 600-dpi PNG.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ONE_COL = 3.5
TWO_COL = 7.16

METHOD_STYLE = {
    "GAT-PPO":      {"color": "#0072B2", "linestyle": "--", "marker": "o"},
    "Heuristic IA": {"color": "#D55E00", "linestyle": "-.", "marker": "s"},
    "Learned IA":   {"color": "#009E73", "linestyle": ":",  "marker": "^"},
    "Full":         {"color": "#CC79A7", "linestyle": "-",  "marker": "D"},
}

def setup_rc():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

def method_style(name, idx=0):
    if name in METHOD_STYLE:
        return METHOD_STYLE[name]
    fallback = [
        {"color":"#56B4E9","linestyle":"-","marker":"o"},
        {"color":"#E69F00","linestyle":"--","marker":"s"},
        {"color":"#000000","linestyle":":","marker":"^"},
        {"color":"#999999","linestyle":"-.","marker":"D"},
    ]
    return fallback[idx % len(fallback)]

def parse_run(spec):
    # Format: METHOD:SEED:PATH
    method, seed, path = spec.split(":", 2)
    return method, int(seed), Path(path)

def read_jsonl_run(path, method, seed):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            r["method"] = method
            r["seed"] = seed
            rows.append(r)
    return pd.DataFrame(rows)

def load_runs(run_specs):
    frames = []
    for spec in run_specs:
        m, s, p = parse_run(spec)
        frames.append(read_jsonl_run(p, m, s))
    if not frames:
        raise ValueError("No runs supplied.")
    return pd.concat(frames, ignore_index=True)

def interval(mean, sd, n, band):
    if band == "none":
        return None, None
    if band == "sd":
        half = sd
    elif band == "sem":
        half = sd / np.sqrt(np.maximum(n, 1))
    elif band == "ci95":
        half = 1.96 * sd / np.sqrt(np.maximum(n, 1))
    else:
        raise ValueError(f"Unknown band: {band}")
    return mean-half, mean+half

def save(fig, outdir, name):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(outdir / f"{name}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)

def convergence(args):
    df = load_runs(args.run)
    fig = plt.figure(figsize=(ONE_COL if args.width=="one" else TWO_COL, args.height))
    ax = fig.add_axes([0.16 if args.width=="one" else 0.10, 0.18, 0.80 if args.width=="one" else 0.87, 0.77])
    methods = list(dict.fromkeys(df["method"].tolist()))
    for i, method in enumerate(methods):
        d = df[(df["method"]==method) & (df["kind"]==args.kind)].copy()
        d = d[pd.notna(d[args.metric])]
        g = d.groupby("iter")[args.metric]
        stat = pd.DataFrame({
            "x": g.mean().index,
            "mean": g.mean().values,
            "sd": g.std(ddof=1).fillna(0).values,
            "n": g.count().values,
        })
        st = method_style(method, i)
        ax.plot(
            stat["x"], stat["mean"], label=method,
            color=st["color"], linestyle=st["linestyle"], linewidth=1.4,
            marker=st["marker"], markersize=3.0,
            markevery=max(1, len(stat)//6),
            markerfacecolor="white", markeredgewidth=0.8,
        )
        lo, hi = interval(stat["mean"].to_numpy(), stat["sd"].to_numpy(),
                          stat["n"].to_numpy(), args.band)
        if lo is not None:
            ax.fill_between(stat["x"], lo, hi, color=st["color"], alpha=0.13, linewidth=0)
    ax.set_xlabel(args.xlabel)
    ax.set_ylabel(args.ylabel)
    ax.grid(axis="y", linewidth=0.45, alpha=0.22)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    save(fig, args.outdir, args.name)

def long_stat(df, xcol, ycol):
    g = df.groupby(["method", xcol])[ycol]
    s = g.agg(["mean","std","count"]).reset_index()
    s["std"] = s["std"].fillna(0)
    return s

def sweep(args):
    df = pd.read_csv(args.csv)
    stat = long_stat(df, args.x_col, args.y_col)
    fig = plt.figure(figsize=(ONE_COL if args.width=="one" else TWO_COL, args.height))
    ax = fig.add_axes([0.16 if args.width=="one" else 0.10, 0.18, 0.80 if args.width=="one" else 0.87, 0.77])
    methods = list(dict.fromkeys(df["method"].tolist()))
    for i, method in enumerate(methods):
        d = stat[stat["method"]==method].sort_values(args.x_col)
        st = method_style(method, i)
        x = d[args.x_col].to_numpy()
        y = d["mean"].to_numpy()
        sd = d["std"].to_numpy()
        n = d["count"].to_numpy()
        ax.plot(x, y, label=method, color=st["color"], linestyle=st["linestyle"],
                marker=st["marker"], linewidth=1.4, markersize=3.5,
                markerfacecolor="white", markeredgewidth=0.8)
        lo, hi = interval(y, sd, n, args.band)
        if lo is not None:
            ax.fill_between(x, lo, hi, color=st["color"], alpha=0.13, linewidth=0)
    ax.set_xlabel(args.xlabel)
    ax.set_ylabel(args.ylabel)
    ax.grid(axis="y", linewidth=0.45, alpha=0.22)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    save(fig, args.outdir, args.name)

def ablation(args):
    df = pd.read_csv(args.csv)
    order = args.order.split(",") if args.order else list(dict.fromkeys(df["method"]))
    fig = plt.figure(figsize=(ONE_COL, args.height))
    ax = fig.add_axes([0.18, 0.20, 0.78, 0.74])
    for i, m in enumerate(order):
        vals = df.loc[df["method"]==m, args.value_col].dropna().to_numpy()
        if len(vals)==0: continue
        mean = vals.mean()
        sd = vals.std(ddof=1) if len(vals)>1 else 0.0
        st = method_style(m, i)
        jitter = np.linspace(-0.07, 0.07, len(vals)) if len(vals)>1 else np.array([0.0])
        ax.scatter(np.full(len(vals), i)+jitter, vals, s=15, facecolors="white",
                   edgecolors=st["color"], linewidths=0.8, zorder=3)
        ax.errorbar(i, mean, yerr=sd, fmt=st["marker"], color=st["color"],
                    markerfacecolor=st["color"], markersize=5, capsize=3,
                    linewidth=1.1, zorder=4)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=args.rotate)
    ax.set_ylabel(args.ylabel)
    ax.grid(axis="y", linewidth=0.45, alpha=0.22)
    ax.set_axisbelow(True)
    save(fig, args.outdir, args.name)

def paired(args):
    df = pd.read_csv(args.csv)
    fig = plt.figure(figsize=(ONE_COL, args.height))
    ax = fig.add_axes([0.19, 0.20, 0.76, 0.74])
    for _, r in df.iterrows():
        ax.plot([0,1], [r[args.before], r[args.after]], color="#8A8A8A",
                linewidth=0.8, alpha=0.75, marker="o", markersize=3.5)
    ax.scatter([0,1], [df[args.before].mean(), df[args.after].mean()],
               s=30, color=["#009E73","#CC79A7"], zorder=5)
    ax.set_xticks([0,1])
    ax.set_xticklabels([args.before_label, args.after_label])
    ax.set_ylabel(args.ylabel)
    ax.grid(axis="y", linewidth=0.45, alpha=0.22)
    ax.set_axisbelow(True)
    save(fig, args.outdir, args.name)

def sensitivity(args):
    df = pd.read_csv(args.csv)
    g = df.groupby(args.x_col)[args.y_col]
    stat = g.agg(["mean","std","count"]).reset_index()
    stat["std"] = stat["std"].fillna(0)
    x = stat[args.x_col].to_numpy()
    y = stat["mean"].to_numpy()
    sd = stat["std"].to_numpy()
    n = stat["count"].to_numpy()
    lo, hi = interval(y, sd, n, args.band)
    fig = plt.figure(figsize=(ONE_COL, args.height))
    ax = fig.add_axes([0.18, 0.19, 0.78, 0.76])
    ax.plot(x, y, color="#CC79A7", linestyle="-", marker="D",
            markersize=4, linewidth=1.4, markerfacecolor="white")
    if lo is not None:
        ax.fill_between(x, lo, hi, color="#CC79A7", alpha=0.13, linewidth=0)
    ax.set_xlabel(args.xlabel)
    ax.set_ylabel(args.ylabel)
    ax.grid(axis="y", linewidth=0.45, alpha=0.22)
    ax.set_axisbelow(True)
    save(fig, args.outdir, args.name)

def ecdf(args):
    df = pd.read_csv(args.csv)
    fig = plt.figure(figsize=(ONE_COL, args.height))
    ax = fig.add_axes([0.17, 0.18, 0.79, 0.77])
    methods = list(dict.fromkeys(df["method"]))
    for i, m in enumerate(methods):
        vals = np.sort(df.loc[df["method"]==m, args.value_col].dropna().to_numpy())
        if len(vals)==0: continue
        y = np.arange(1, len(vals)+1)/len(vals)
        st = method_style(m, i)
        ax.step(vals, y, where="post", label=m, color=st["color"],
                linestyle=st["linestyle"], linewidth=1.4)
    ax.set_xlabel(args.xlabel)
    ax.set_ylabel("Empirical CDF")
    ax.grid(axis="y", linewidth=0.45, alpha=0.22)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    save(fig, args.outdir, args.name)

def build_parser():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("convergence")
    c.add_argument("--run", action="append", required=True, help="METHOD:SEED:PATH")
    c.add_argument("--metric", required=True)
    c.add_argument("--kind", choices=["eval","train"], default="eval")
    c.add_argument("--band", choices=["sd","sem","ci95","none"], default="sd")
    c.add_argument("--xlabel", default="Training iteration")
    c.add_argument("--ylabel", required=True)
    c.add_argument("--width", choices=["one","two"], default="one")
    c.add_argument("--height", type=float, default=2.45)
    c.add_argument("--name", required=True)
    c.add_argument("--outdir", default="paper_figures")

    s = sub.add_parser("sweep")
    s.add_argument("--csv", required=True)
    s.add_argument("--x-col", required=True)
    s.add_argument("--y-col", required=True)
    s.add_argument("--xlabel", required=True)
    s.add_argument("--ylabel", required=True)
    s.add_argument("--band", choices=["sd","sem","ci95","none"], default="sd")
    s.add_argument("--width", choices=["one","two"], default="one")
    s.add_argument("--height", type=float, default=2.45)
    s.add_argument("--name", required=True)
    s.add_argument("--outdir", default="paper_figures")

    a = sub.add_parser("ablation")
    a.add_argument("--csv", required=True)
    a.add_argument("--value-col", required=True)
    a.add_argument("--ylabel", required=True)
    a.add_argument("--order", default="")
    a.add_argument("--rotate", type=float, default=15)
    a.add_argument("--height", type=float, default=2.55)
    a.add_argument("--name", required=True)
    a.add_argument("--outdir", default="paper_figures")

    q = sub.add_parser("paired")
    q.add_argument("--csv", required=True)
    q.add_argument("--before", required=True)
    q.add_argument("--after", required=True)
    q.add_argument("--before-label", required=True)
    q.add_argument("--after-label", required=True)
    q.add_argument("--ylabel", required=True)
    q.add_argument("--height", type=float, default=2.55)
    q.add_argument("--name", required=True)
    q.add_argument("--outdir", default="paper_figures")

    t = sub.add_parser("sensitivity")
    t.add_argument("--csv", required=True)
    t.add_argument("--x-col", required=True)
    t.add_argument("--y-col", required=True)
    t.add_argument("--xlabel", required=True)
    t.add_argument("--ylabel", required=True)
    t.add_argument("--band", choices=["sd","sem","ci95","none"], default="sd")
    t.add_argument("--height", type=float, default=2.45)
    t.add_argument("--name", required=True)
    t.add_argument("--outdir", default="paper_figures")

    e = sub.add_parser("ecdf")
    e.add_argument("--csv", required=True)
    e.add_argument("--value-col", required=True)
    e.add_argument("--xlabel", required=True)
    e.add_argument("--height", type=float, default=2.45)
    e.add_argument("--name", required=True)
    e.add_argument("--outdir", default="paper_figures")

    return p

def main():
    setup_rc()
    args = build_parser().parse_args()
    globals()[args.cmd](args)

if __name__ == "__main__":
    main()
