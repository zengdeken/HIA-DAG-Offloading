#!/usr/bin/env python
"""Cross-380 memorization probe: same split-trained checkpoints, evaluated on
the full 380-structure pool (300 seen + 80 held-out) vs the 80-only pool."""
import json
import glob
import os


def load(pat):
    out = {}
    for f in sorted(glob.glob(pat)):
        d = json.load(open(f, encoding="utf-8"))
        d = d.get("summary", d)
        s = os.path.basename(os.path.dirname(f)).split("seed")[-1]
        out[s] = d
    return out


def wc(d):
    v = d.get("weighted_cost")
    return v["mean"] if isinstance(v, dict) else v


# held-out 80-pool per-seed means (from ALI_SPLIT_COMPARE_20261223.md)
TEST80 = {"armT": [1.3227, 1.3679, 1.3483, 1.3316, 1.3523],
          "armY1": [1.3886, 1.3528, 1.3817, 1.3211, 1.3049],
          "dtodrl": [1.4723, 1.3882, 1.4103, 1.4799, 1.4366]}

print("cross380 (380-pool incl. 300 seen structures) vs test80 (unseen only),")
print("same checkpoints, same scenario stream:")
for k in ("armT", "armY1", "dtodrl"):
    if k == "dtodrl":
        c = load("outputs/server_eval_20261222/ali_split_cross380/"
                 "a4_dtodrlali_cross380_seed*/*_summary.json")
    else:
        c = load("outputs/server_eval_20261222/ali_split_cross380/"
                 f"a4_{k}ali_cross380_seed*/*_summary.json")
    if len(c) < 5:
        print("  %s: only %d seeds so far, skipped" % (k, len(c)))
        continue
    v380 = [wc(c[s]) for s in sorted(c)]
    v80 = TEST80[k]
    m380 = sum(v380) / 5
    m80 = sum(v80) / 5
    vals = " ".join("%.4f" % x for x in v380)
    print("  %s: 380-pool %s | mean %.4f" % (k, vals, m380))
    print("       80-pool mean %.4f  |  seen-pool advantage = %+.4f (%+.1f%%)"
          % (m80, m380 - m80, (m380 - m80) / m80 * 100))
    wins = sum(1 for a, b in zip(v380, v80) if a < b)
    print("       per-seed 380-pool lower: %d/5" % wins)
