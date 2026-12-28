#!/usr/bin/env bash
# Eval-only pass for C2 (--no-psc) checkpoints whose training already finished.
#   usage: bash scripts/eval_c2.sh <SEED> [GPU]
# The checkpoint directory tag drops the "psc" token when PSC is disabled, so
# everything is discovered by globbing instead of assuming a name.
set -u
SEED=${1:?usage: eval_c2.sh SEED [GPU]}
GPU=${2:-0}
PY=/root/autodl-tmp/HGA/bin/python
ROOT=outputs/armX_nopsc_seed${SEED}

export CUDA_VISIBLE_DEVICES=$GPU
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-6}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-6}

say() { echo "[$(date +%H:%M:%S)] evalC2_s${SEED}(gpu${GPU}): $*"; }

CK=$(ls -d $ROOT/ckpt/*/ 2>/dev/null | head -1)
if [ -z "$CK" ]; then say "NO_CKPT_DIR"; exit 1; fi
RAW=$(ls $CK*_iter0300.pt 2>/dev/null | head -1)
if [ -z "$RAW" ]; then say "NO_ITER0300 in $CK"; exit 1; fi
say "ckpt dir = $CK"
say "raw      = $RAW"

mkdir -p outputs/dumps
say "eval iter0300 (200 eps)"
DSH_COST_DUMP="outputs/dumps/armX_nopsc_seed${SEED}_iter0300.json" \
  $PY -u experiments/evaluate_paper.py --method learned_ia \
  --checkpoint "$RAW" --episodes 200 --test-seed 2000003 \
  --output-dir "$ROOT/eval_iter0300" > "$ROOT/eval_raw.log" 2>&1
say "raw eval rc=$?"

say "swa3 averaging"
$PY experiments/avg_ckpt.py --ckpt-dir "$CK" --pattern "*_iter*.pt" \
  --last 3 --out "$CK/swa3_iter0300.pt" > "$ROOT/avg.log" 2>&1
say "avg rc=$?"

say "eval swa3 (200 eps)"
DSH_COST_DUMP="outputs/dumps/armX_nopsc_seed${SEED}_swa3.json" \
  $PY -u experiments/evaluate_paper.py --method learned_ia \
  --checkpoint "$CK/swa3_iter0300.pt" --episodes 200 --test-seed 2000003 \
  --output-dir "$ROOT/eval_swa3" > "$ROOT/eval_swa.log" 2>&1
say "swa eval rc=$?"
say "DONE seed $SEED"
