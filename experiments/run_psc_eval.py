"""Evaluate the existing PSC-ablation checkpoints (no training needed).

Every ckpt carries its own resolved ``config`` payload, so we rebuild the env
and the network exactly as they were trained (n_apps=4 / tasks 12-16 in this
lineage). Nothing is overridden except the frozen evaluation protocol.

Groups (all inside the same ``conflict_stress_cost`` lineage, so comparable):

    full_v3_seed{0..4}        default shaping_coef 0.5, PSC on
    lambda_psc01_seed{0..2}   shaping_coef 0.1
    lambda_psc025_seed{0..2}  shaping_coef 0.25
    lambda_psc100_seed{0..2}  shaping_coef 1.0
    v3_nopsc_seed{0..4}       PSC disabled (shaping off)
    v3_posthoc_seed{0..4}     post-hoc block shaping variant

Writes ``outputs/dumps/pscabl_<run>.json`` (cost split per app) and the usual
``outputs/psc_abl/<run>/eval/*_summary.json``.
"""
from __future__ import annotations

import glob
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import torch  # noqa: E402
import yaml  # noqa: E402

PY = sys.executable
GROUPS = [
    "outputs/full_v3_seed*",
    "outputs/lambda_psc01_seed*",
    "outputs/lambda_psc025_seed*",
    "outputs/lambda_psc100_seed*",
    "outputs/v3_nopsc_seed*",
    "outputs/v3_posthoc_seed*",
]


def main():
    runs = []
    for pat in GROUPS:
        for d in sorted(glob.glob(pat)):
            if not os.path.isdir(d):
                continue
            cks = sorted(glob.glob(os.path.join(d, "checkpoints", "*", "*iter0300.pt")))
            if not cks:
                print(f"[skip] no iter0300 in {d}")
                continue
            runs.append((d, cks[0]))

    print(f"[psc-abl] {len(runs)} runs to evaluate", flush=True)
    tmpdir = Path(tempfile.mkdtemp(prefix="pscabl_"))
    done = failed = 0

    for i, (d, ck) in enumerate(runs, 1):
        name = os.path.basename(d.rstrip("/"))
        outdir = f"outputs/psc_abl/{name}/eval"
        if glob.glob(os.path.join(outdir, "*_summary.json")):
            print(f"[{i}/{len(runs)}] {name}: already evaluated, skip", flush=True)
            done += 1
            continue

        payload = torch.load(ck, map_location="cpu", weights_only=False)
        cfg = payload["config"]
        psc = payload.get("psc_config") or {}
        method = "full" if bool(psc.get("enabled", False)) else "learned_ia"
        cfg_path = tmpdir / f"{name}.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))

        env = dict(os.environ)
        env["DSH_COST_DUMP"] = f"outputs/dumps/pscabl_{name}.json"
        env.setdefault("OMP_NUM_THREADS", "4")
        cmd = [
            PY, "-u", "experiments/evaluate_paper.py",
            "--method", method,
            "--checkpoint", ck,
            "--config", str(cfg_path),
            "--episodes", "200",
            "--test-seed", "2000003",
            "--output-dir", outdir,
        ]
        print(f"[{i}/{len(runs)}] {name}: method={method} "
              f"shaping_coef={psc.get('shaping_coef')} enabled={psc.get('enabled')}",
              flush=True)
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if r.returncode != 0:
            failed += 1
            print(f"    FAILED rc={r.returncode}\n{r.stdout[-800:]}\n{r.stderr[-1500:]}",
                  flush=True)
        else:
            done += 1
            tail = [ln for ln in r.stdout.splitlines() if "weighted_cost" in ln][:1]
            print("    ok " + (tail[0].strip() if tail else ""), flush=True)

    print(f"[psc-abl] finished: ok={done} failed={failed}", flush=True)


if __name__ == "__main__":
    main()
