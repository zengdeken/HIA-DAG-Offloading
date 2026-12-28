"""Insert the real-trace patch hook into the two evaluators (safe version).

The hook is inserted immediately after the config is loaded, before any env is
constructed, so no loop body is touched.
"""
import io
import sys

ROOT = "/root/autodl-tmp/phase4-revised/"

HOOK = (
    "\n    # trace-driven parameters "
    "(no-op unless env.param_source == 'realtrace')\n"
    "    try:\n"
    "        import realtrace_patch as _rtp\n"
    "        _rtp.apply_patch({cfg})\n"
    "    except ImportError:\n"
    "        pass\n"
)


def patch_file(path, anchors, cfg_expr):
    src = io.open(path, encoding="utf-8").read()
    if "realtrace_patch" in src:
        print("already patched:", path)
        return
    for a in anchors:
        if a in src:
            src = src.replace(a, a + HOOK.format(cfg=cfg_expr), 1)
            io.open(path, "w", encoding="utf-8").write(src)
            print("patched:", path, "| anchor:", a.strip())
            return
    print("NO ANCHOR FOUND:", path)
    sys.exit(1)


patch_file(
    ROOT + "experiments/evaluate_paper.py",
    ["    eval_cfg = load_config(args.config) if args.config "
     "else copy.deepcopy(policy_cfg)\n"],
    "eval_cfg",
)

patch_file(
    ROOT + "experiments/evaluate_rule_paper.py",
    ["    eval_cfg = load_config(args.config)\n"],
    "eval_cfg",
)
