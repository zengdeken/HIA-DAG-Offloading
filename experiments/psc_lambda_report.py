"""PSC (potential-based shaping) ablation report.

Reads the ``pscabl_*`` cost dumps produced by ``run_psc_eval.py`` and rebuilds
the main metric offline for every shaping configuration, with the same weights
as the paper (lambda_ms = 0, i.e. the training objective).

Groups map one-to-one onto shaping_coef values:

    lambda 0.0  -> v3_nopsc_seed*        (PSC disabled)
    lambda 0.1  -> lambda_psc01_seed*
    lambda 0.25 -> lambda_psc025_seed*
    lambda 0.5  -> full_v3_seed*         (the shipped default)
    lambda 1.0  -> lambda_psc100_seed*
    posthoc     -> v3_posthoc_seed*      (block shaping variant)

All runs share the frozen stream (test_seed 2000003, episode i -> same scenario
for everybody), so episode-level pairing is legitimate *within a family*.
Significance is still reported two ways: episode pairing (pseudo-replication,
seed-averaged) and the training-run level t statistic, because the honest unit
of replication is the training run.

Usage:
    python experiments/psc_lambda_report.py --out outputs/dumps/psc_report
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

W = dict(alpha=1.0, beta=0.35, lambda_ddl=1.0, eta=0.20, kappa_cloud=0.06, lambda_ms=0.0)

GROUPS = [
    (0.0, "v3_nopsc_seed*", "nopsc"),
    (0.1, "lambda_psc01_seed*", "lam0.1"),
    (0.25, "lambda_psc025_seed*", "lam0.25"),
    (0.5, "full_v3_seed*", "lam0.5"),
    (1.0, "lambda_psc100_seed*", "lam1.0"),
    (None, "v3_posthoc_seed*", "posthoc"),
]


def ep_cost(ep, w):
    apps = ep["apps"]
    if not apps:
        return float("nan")
    base = sum(
        w["alpha"] * a["T_hat"] + w["beta"] * a["E_hat"] + w["lambda_ddl"] * a["D_k"]
        + w["eta"] * a["LB_k"] + w["kappa_cloud"] * a["cloud"]
        for a in apps
    ) / len(apps)
    ref = ep.get("ref") or 1e-9
    return base + w["lambda_ms"] * ep["makespan"] / ref


def load_series(path):
    d = json.load(open(path))
    return [ep_cost(e, W) for e in d["episodes"]]


def load_group(pattern, dumps_dir="outputs/dumps"):
    out = []
    for p in sorted(glob.glob(os.path.join(dumps_dir, f"pscabl_{pattern[:-1]}" + "*.json"))):
        # pscabl_<run>.json where <run> matches the run-dir glob
        name = os.path.basename(p)[len("pscabl_"):-len(".json")]
        import fnmatch
        if fnmatch.fnmatch(name, pattern):
            out.append((name, load_series(p)))
    return out


def paired_bootstrap(a, b, iters=20000, seed=0):
    import numpy as np
    rng = np.random.default_rng(seed)
    a = np.asarray(a); b = np.asarray(b)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    d = a - b
    idx = rng.integers(0, n, size=(iters, n))
    boot = d[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = 2.0 * min((boot <= 0).mean(), (boot >= 0).mean())
    return dict(n=n, mean_diff=float(d.mean()), ci95=[float(lo), float(hi)],
                p_value=float(min(1.0, p)), win_rate=float((d < 0).mean()))


def welch(a, b):
    import numpy as np
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = (va + vb) ** 0.5
    return float((a.mean() - b.mean()) / se) if se > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dumps-dir", default="outputs/dumps")
    ap.add_argument("--out", default="outputs/dumps/psc_report")
    args = ap.parse_args()

    import numpy as np

    groups = {}
    for lam, pat, label in GROUPS:
        runs = load_group(pat, args.dumps_dir)
        if not runs:
            print(f"[warn] no dumps for {label} ({pat})")
            continue
        # per-run mean (unit of replication = one training run)
        run_means = [float(np.mean(s)) for _, s in runs]
        # seed-averaged per-episode series (for pairing)
        n = min(len(s) for _, s in runs)
        series = np.mean([s[:n] for _, s in runs], axis=0)
        groups[label] = dict(lam=lam, runs=len(runs), run_means=run_means,
                             mean=float(np.mean(run_means)),
                             sd=float(np.std(run_means, ddof=1)) if len(run_means) > 1 else 0.0,
                             series=series)

    lines = []
    hdr = "| shaping | runs | weighted_cost (run-level) | per-run | vs nopsc (run t) | vs nopsc (paired, seed-avg) |"
    lines.append(hdr)
    lines.append("|---|---|---|---|---|---|")

    base = groups.get("nopsc")
    rows = []
    for label, g in groups.items():
        cells = [f"{g['lam']}" if g["lam"] is not None else "posthoc", str(g["runs"]),
                 f"{g['mean']:.4f} ± {g['sd']:.4f}",
                 " ".join(f"{x:.4f}" for x in sorted(g["run_means"]))]
        if base is not None and label != "nopsc":
            t = welch(g["run_means"], base["run_means"])
            tb = paired_bootstrap(g["series"], base["series"])
            cells.append(f"Δ={g['mean']-base['mean']:+.4f}, t={t:+.2f}")
            cells.append(f"Δ={tb['mean_diff']:+.4f}, p={tb['p_value']:.4f}, win={tb['win_rate']:.2f}")
        else:
            cells += ["-", "-"]
        rows.append(cells)

    order = ["nopsc", "lam0.1", "lam0.25", "lam0.5", "lam1.0", "posthoc"]
    for label in order:
        if label in groups:
            g = groups[label]
            cells = [f"{g['lam']}" if g["lam"] is not None else "posthoc", str(g["runs"]),
                     f"{g['mean']:.4f} ± {g['sd']:.4f}",
                     " ".join(f"{x:.4f}" for x in sorted(g["run_means"]))]
            if base is not None and label != "nopsc":
                t = welch(g["run_means"], base["run_means"])
                tb = paired_bootstrap(g["series"], base["series"])
                cells.append(f"Δ={g['mean']-base['mean']:+.4f}, t={t:+.2f}")
                cells.append(f"Δ={tb['mean_diff']:+.4f}, p={tb['p_value']:.4f}, win={tb['win_rate']:.2f}")
            else:
                cells += ["-", "-"]
            lines.append("| " + " | ".join(cells) + " |")

    text = "\n".join(lines)
    print(text)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out + ".md").write_text("# PSC / lambda ablation\n\n" + text + "\n")
    json.dump({k: dict(lam=v["lam"], runs=v["runs"], mean=v["mean"], sd=v["sd"],
                       run_means=v["run_means"]) for k, v in groups.items()},
              open(args.out + ".json", "w"), indent=2)


if __name__ == "__main__":
    main()
