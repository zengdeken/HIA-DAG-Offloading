#!/usr/bin/env python
"""Generate ali test-subset variants of the diamond perturbation configs.

Each output file configs/ali_test_<variant>.yaml inherits the diamond variant
config and overrides env.topology_mix to the held-out 80-structure test subset.
Proven merge pattern (same as configs/gen_ali_v2018.yaml).

Run from the repo root:  /root/autodl-tmp/HGA/bin/python ali_test_variants.py
"""
import os

VARIANTS = (
    ["scaleapp10", "scaleapp20", "scaleapp40",
     "gen_srv5", "gen_srv8",
     "sw_bw05", "sw_bw20", "sw_q2", "sw_q4", "sw_dl_tight", "sw_dl_loose",
     "gen_ali_v2018_a8"]
    + ["cloud_sweep_p%d_w%d" % (p, w) for p in (2, 4, 8) for w in (1, 2, 4)]
)

TEMPLATE = ("# ali test-subset variant of {v}.yaml (held-out split experiment).\n"
            "# Structures from the 80-job held-out pool; all other env params\n"
            "# inherited unchanged from the diamond variant.\n"
            "inherit: {v}.yaml\n"
            "env:\n"
            "  topology_mix: [ali_v2018_test]\n")


def main():
    made, skipped = [], []
    for v in VARIANTS:
        base = "configs/%s.yaml" % v
        if not os.path.exists(base):
            print("MISSING BASE:", base)
            continue
        out = "configs/ali_test_%s.yaml" % v
        if os.path.exists(out):
            skipped.append(v)
            continue
        with open(out, "w", encoding="utf-8") as f:
            f.write(TEMPLATE.format(v=v))
        made.append(v)
    print("made:", len(made), made)
    print("skipped (already exist):", len(skipped), skipped)


if __name__ == "__main__":
    main()
