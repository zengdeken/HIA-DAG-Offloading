#!/usr/bin/env python
"""Append the ali train/test subset templates to envs/dag_generator.py.

Purely additive (preregistered, PREREGISTRATION_20261223_ali_split.md):
- backs up the current file to envs/dag_generator.py.bak_20261223_presplit
- appends two templates reading envs/ali_v2018_library_{train,test}.json
- the original topology_ali_v2018 and _ALI_LIB_CACHE are untouched
- idempotent: exits cleanly if the block is already present
- verifies with py_compile + TEMPLATES registration check

Run from the repo root:
    /root/autodl-tmp/HGA/bin/python patch_dag_generator_split.py
"""
import os
import py_compile
import shutil
import sys

GEN = "envs/dag_generator.py"
BAK = "envs/dag_generator.py.bak_20261223_presplit"
MARK = "ali_v2018_train"

BLOCK = '''

# ---- ali_v2018 train/test library subsets (added 2026-12-23, purely additive) ----
# Preregistered held-out split (seed 20261223; 300 train / 80 test jobs, disjoint).
# The two subset files were written by ali_split_library.py. The original
# topology_ali_v2018 above is untouched. Revert: delete this block and the two
# subset files; backups: dag_generator.py.bak_20261223_presplit (pre-split) and
# /root/autodl-tmp/backup_ali_v1_20261223/dag_generator.py (identical).
_ALI_LIB_CACHE_BY_NAME = {}


def _ali_library(fname):
    if fname not in _ALI_LIB_CACHE_BY_NAME:
        import json as _json
        import os as _os
        _p = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), fname)
        with open(_p, encoding="utf-8") as _f:
            _ALI_LIB_CACHE_BY_NAME[fname] = _json.load(_f)
    return _ALI_LIB_CACHE_BY_NAME[fname]


def _make_ali_template(fname):
    def _topology(rng, n_tasks, **_kw):
        lib = _ali_library(fname)
        dag = lib[int(rng.integers(0, len(lib)))]
        return [list(l) for l in dag["layers"]], [tuple(a) for a in dag["arcs"]]
    return _topology


TEMPLATES["ali_v2018_train"] = _make_ali_template("ali_v2018_library_train.json")
TEMPLATES["ali_v2018_test"] = _make_ali_template("ali_v2018_library_test.json")
'''


def main():
    with open(GEN, encoding="utf-8") as f:
        src = f.read()
    if MARK in src:
        print("already patched, nothing to do")
        return
    if "ali_v2018" not in src:
        sys.exit("unexpected: ali_v2018 template missing from generator")
    if not os.path.exists(BAK):
        shutil.copy2(GEN, BAK)
        print(f"backup written: {BAK}")
    with open(GEN, "a", encoding="utf-8") as f:
        f.write(BLOCK)
    py_compile.compile(GEN, doraise=True)
    print("py_compile OK")

    # registration smoke check
    sys.path.insert(0, ".")
    import importlib
    import envs.dag_generator as dg
    importlib.reload(dg)
    need = ["ali_v2018", "ali_v2018_train", "ali_v2018_test",
            "diamond", "chain", "fft", "gauss", "montage", "epigenomics"]
    missing = [t for t in need if t not in dg.TEMPLATES]
    assert not missing, f"missing templates: {missing}"
    print("TEMPLATES registered:", sorted(t for t in dg.TEMPLATES
                                          if t.startswith("ali")))


if __name__ == "__main__":
    main()
