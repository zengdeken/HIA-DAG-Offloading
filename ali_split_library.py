#!/usr/bin/env python
"""Split the ali_v2018 library into disjoint train/test job subsets.

Preregistered (PREREGISTRATION_20261223_ali_split.md): seed 20261223,
stratified by (node-count bucket, max-ready-width bucket), proportional
allocation, exactly 80 test / 300 train, disjoint by job id.
Writes envs/ali_v2018_library_{train,test}.json (entries verbatim, order
shuffled within each file) and prints distribution stats for both subsets.

Run from the repo root (/root/autodl-tmp/phase4-revised):
    /root/autodl-tmp/HGA/bin/python ali_split_library.py
Refuses to overwrite existing outputs unless --force.
"""
import json
import random
import sys
from collections import defaultdict

LIB = "envs/ali_v2018_library.json"
TRAIN_OUT = "envs/ali_v2018_library_train.json"
TEST_OUT = "envs/ali_v2018_library_test.json"
SPLIT_SEED = 20261223
N_TEST = 80


def nbucket(n):
    return "n10-12" if n <= 12 else ("n13-16" if n <= 16 else "n17-20")


def wbucket(w):
    return "w1-3" if w <= 3 else ("w4-7" if w <= 7 else "w8-18")


def stats(entries):
    ns = [d["n"] for d in entries]
    ws = [d["w"] for d in entries]
    return (len(entries), sum(ns) / len(ns), min(ns), max(ns),
            sum(ws) / len(ws), min(ws), max(ws))


def dist_table(entries, label):
    groups = defaultdict(int)
    for d in entries:
        groups[(nbucket(d["n"]), wbucket(d["w"]))] += 1
    print(f"--- {label} ---")
    for key in sorted(groups):
        print(f"  {key[0]:7s} x {key[1]:6s}: {groups[key]}")


def main():
    force = "--force" in sys.argv
    import os
    for p in (TRAIN_OUT, TEST_OUT):
        if os.path.exists(p) and not force:
            sys.exit(f"refusing to overwrite existing {p} (use --force)")
    with open(LIB, encoding="utf-8") as f:
        lib = json.load(f)
    assert len(lib) == 380, f"expected 380 jobs, got {len(lib)}"
    job_ids = [d["job"] for d in lib]
    assert len(set(job_ids)) == len(job_ids), "duplicate job ids"

    # stratify, shuffle within strata with the frozen seed
    rng = random.Random(SPLIT_SEED)
    groups = defaultdict(list)
    for d in lib:
        groups[(nbucket(d["n"]), wbucket(d["w"]))].append(d)
    for g in groups.values():
        g.sort(key=lambda d: d["job"])
        rng.shuffle(g)

    # largest-remainder proportional allocation to exactly N_TEST
    total = len(lib)
    raw = {k: N_TEST * len(g) / total for k, g in groups.items()}
    alloc = {k: int(v) for k, v in raw.items()}
    order = sorted(groups, key=lambda k: (raw[k] - alloc[k]), reverse=True)
    extra = N_TEST - sum(alloc.values())
    for k in order[:extra]:
        alloc[k] += 1

    test, train = [], []
    for k, g in groups.items():
        test.extend(g[:alloc[k]])
        train.extend(g[alloc[k]:])

    # ---- assertions: mutual exclusion + coverage + integrity ----
    tj = {d["job"] for d in test}
    rj = {d["job"] for d in train}
    assert not (tj & rj), "train/test job overlap!"
    assert tj | rj == set(job_ids), "split does not cover the library"
    assert len(test) == N_TEST and len(train) == total - N_TEST
    for d in train + test:
        missing = {"job", "layers", "arcs", "w", "n"} - set(d.keys())
        assert not missing, f"{d['job']}: missing {missing}"
        flat = [x for l in d["layers"] for x in l]
        assert sorted(flat) == list(range(d["n"])), f"bad layers in {d['job']}"
        for u, v in d["arcs"]:
            assert 0 <= u < v < d["n"], f"bad arc {u},{v} in {d['job']}"

    rng.shuffle(train)
    rng.shuffle(test)
    with open(TRAIN_OUT, "w", encoding="utf-8") as f:
        json.dump(train, f)
    with open(TEST_OUT, "w", encoding="utf-8") as f:
        json.dump(test, f)

    print(f"split seed {SPLIT_SEED}: train {len(train)} / test {len(test)}")
    a, b = stats(train), stats(test)
    print(f"train: n={len(train)} mean_n={a[1]:.2f} [{a[2]}..{a[3]}] "
          f"mean_w={a[4]:.2f} [{a[5]}..{a[6]}]")
    print(f"test : n={len(test)} mean_n={b[1]:.2f} [{b[2]}..{b[3]}] "
          f"mean_w={b[4]:.2f} [{b[5]}..{b[6]}]")
    dist_table(train, "train")
    dist_table(test, "test")
    print("OK: mutual exclusion verified, files written")


if __name__ == "__main__":
    main()
