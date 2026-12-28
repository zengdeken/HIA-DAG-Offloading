"""Dependency-free test runner.

Usage:
    python tests/run_tests.py            # auto: runs torch tests only if torch present
    python tests/run_tests.py --no-torch # force-skip torch-dependent suites
"""
import importlib
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CORE_MODULES = ["tests.test_dag_generator", "tests.test_env_step",
                "tests.test_smdp_discount", "tests.test_reward",
                "tests.test_gae", "tests.test_featurizer",
                "tests.test_ia_arbitration", "tests.test_pbrs"]
TORCH_MODULES = ["tests.test_gat_shapes", "tests.test_actor_critic",
                 "tests.test_ppo_update", "tests.test_ia_coordinator",
                 "tests.test_potential"]


def _has_torch():
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def main():
    force_no_torch = "--no-torch" in sys.argv
    modules = list(CORE_MODULES)
    if _has_torch() and not force_no_torch:
        modules += TORCH_MODULES
    else:
        print("[info] torch not found or skipped -> running CORE suites only\n")

    passed = failed = 0
    for mod_name in modules:
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            print(f"FAIL  (import) {mod_name}")
            traceback.print_exc()
            failed += 1
            continue
        for fn_name in sorted(dir(mod)):
            if fn_name.startswith("test_"):
                try:
                    getattr(mod, fn_name)()
                    print(f"PASS  {mod_name}.{fn_name}")
                    passed += 1
                except Exception:
                    print(f"FAIL  {mod_name}.{fn_name}")
                    traceback.print_exc()
                    failed += 1
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
