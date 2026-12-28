"""Collect per-training-seed held-out weighted costs for the Full-v3-fixed vs
S2S-DRL seed-level significance analysis.

Sources:
  Full-v3-fixed seeds 0-4 : outputs/paper_eval_main_v3fixed/full_trainseed*_
                            iter0300_testseed2000003_n200_summary.json
  S2S-DRL seeds 0-4       : outputs/strong_baselines_v1/s2s_drl/
                            eval_main_5x200_retrained/  (paper baseline set)
  S2S-DRL seeds 5-7       : outputs/strong_baselines_v1/s2s_drl/
                            formal300_extra/eval_main/  (new seeds)

Writes outputs/s2s_seed_costs.json with per-seed means for offline stats.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

S2S_SETS = [
    ("formal300_extra", ROOT / "outputs/strong_baselines_v1/s2s_drl/formal300_extra/eval_main"),
    ("retrained_5x200", ROOT / "outputs/strong_baselines_v1/s2s_drl/eval_main_5x200_retrained"),
    ("formal300", ROOT / "outputs/strong_baselines_v1/s2s_drl/formal300/eval_main"),
]


def seed_of(name: str, method: str) -> int:
    m = re.search(rf"{method}_trainseed(\d+)_iter0300", name)
    return int(m.group(1)) if m else -1


def _weighted_cost(d: dict) -> dict:
    wc = None
    if isinstance(d.get("summary"), dict) and "weighted_cost" in d["summary"]:
        wc = d["summary"]["weighted_cost"]
    elif isinstance(d.get("metrics"), dict) and "weighted_cost" in d["metrics"]:
        wc = d["metrics"]["weighted_cost"]
    elif "weighted_cost" in d:
        wc = d["weighted_cost"]
    if wc is None:
        raise KeyError(f"no weighted_cost in keys={sorted(d)[:8]}")
    if "sd" not in wc and "std" in wc:
        wc = dict(wc, sd=wc["std"])
    return wc


def collect(pattern: str, method: str, label: str):
    out = {}
    for f in sorted(ROOT.glob(pattern)):
        s = seed_of(f.name, method)
        if s < 0:
            continue
        d = json.load(open(f))
        wc = _weighted_cost(d)
        out[s] = dict(source=label, file=str(f.relative_to(ROOT)),
                      mean=float(wc["mean"]), sd=float(wc.get("sd", 0.0)),
                      n=int(wc.get("n", 0)))
    return out


def main():
    full = collect("outputs/paper_eval_main_v3fixed/full_trainseed*_summary.json",
                   "full", "paper_eval_main_v3fixed")
    s2s = {}
    for label, base in S2S_SETS:
        if not base.is_dir():
            continue
        for s, rec in collect(str(base.relative_to(ROOT)) +
                              "/s2s_drl_trainseed*_summary.json",
                              "s2s_drl", label).items():
            if s not in s2s:  # earlier entries in S2S_SETS take priority
                s2s[s] = rec

    print(f"{'method':>6} {'seed':>4} {'source':>18} {'cost_mean':>10}")
    for s in sorted(full):
        r = full[s]
        print(f"{'Full':>6} {s:>4} {r['source']:>18} {r['mean']:>10.4f}")
    for s in sorted(s2s):
        r = s2s[s]
        print(f"{'S2S':>6} {s:>4} {r['source']:>18} {r['mean']:>10.4f}")

    common = sorted(set(full) & set(s2s))
    wins = sum(1 for s in common if full[s]["mean"] < s2s[s]["mean"])
    print(f"\ncommon seeds: {common} | Full wins {wins}/{len(common)}")
    print(f"Full n={len(full)}, S2S n={len(s2s)}"
          + (" (waiting for seeds 5-7)" if len(s2s) < 8 else ""))

    out = dict(full={s: full[s] for s in sorted(full)},
               s2s={s: s2s[s] for s in sorted(s2s)})
    dest = ROOT / "outputs/s2s_seed_costs.json"
    json.dump(out, open(dest, "w"), indent=2)
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
