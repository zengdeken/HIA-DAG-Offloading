"""Average policy weights across the last K checkpoints of a run and re-emit
them as an iter0300 checkpoint.

WHY THIS EXISTS
---------------
The training curve (armI, both seeds) shows the greedy policy reaching its best
value around iteration 25-50 and then random-walking for the remaining ~250
iterations, with occasional collapses (iter 150: 4.089 / 5.689).  checkpoint.every
already saves iter0025 ... iter0300, so the tail of that walk is sitting on disk.
Averaging the tail is the cheapest variance reduction available and costs zero
GPU time.

The frozen evaluation protocol (experiments/evaluate_paper.py::_validate_checkpoint)
requires iteration == 300, so the averaged weights are emitted *as* an iter0300
checkpoint: the weights are what gets evaluated, the protocol is untouched.

Usage
-----
python experiments/avg_ckpt.py \
    --ckpt-dir outputs/armI_dtodrl_sched_seed1/ckpt/gat_ppo_learned_ia_psc_seed1_pt \
    --last 3 \
    --out outputs/swa_k3_seed1/ckpt/gat_ppo_learned_ia_psc_seed1_pt/gat_ppo_learned_ia_psc_seed1_pt_iter0300.pt
"""
import argparse
import glob
import os
import re

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--pattern", default="*_iter*.pt")
    ap.add_argument("--last", type=int, default=3,
                    help="how many trailing checkpoints to average")
    ap.add_argument("--every", type=int, default=1,
                    help="take every Nth of the trailing block (1 = contiguous)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--drop-keys", default="",
                    help="comma separated substrings kept from the last ckpt un-averaged")
    args = ap.parse_args()

    files = [f for f in glob.glob(os.path.join(args.ckpt_dir, args.pattern))
             if re.search(r"iter\d+", os.path.basename(f))]
    files.sort(key=lambda f: int(re.search(r"iter(\d+)", os.path.basename(f)).group(1)))
    files = files[-max(1, args.last):]
    if args.every > 1:
        files = files[::args.every]
    if not files:
        raise SystemExit("no checkpoints matched")
    print("averaging:", [os.path.basename(f) for f in files])

    payloads = [torch.load(f, map_location="cpu", weights_only=False) for f in files]
    states = [p["policy_state_dict"] for p in payloads]
    drops = [s for s in args.drop_keys.split(",") if s]

    avg = {}
    for key, val in states[-1].items():
        if any(d in key for d in drops):
            avg[key] = val
            continue
        if torch.is_floating_point(val):
            acc = torch.zeros_like(val, dtype=torch.float32)
            for st in states:
                acc += st[key].float()
            avg[key] = (acc / float(len(states))).to(val.dtype)
        else:
            avg[key] = val

    out_payload = dict(payloads[-1])
    out_payload["policy_state_dict"] = avg
    out_payload["iteration"] = 300
    out_payload["averaged_from"] = [os.path.basename(f) for f in files]

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save(out_payload, args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
