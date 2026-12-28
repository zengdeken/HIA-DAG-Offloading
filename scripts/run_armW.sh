#!/usr/bin/env bash
# armW = armT + PSC off.  Usage: run_armW.sh <SEED> <GPU>
set -u
SEED=$1
GPU=$2
ROOT=outputs/armW_nopsc_seed${SEED}
PY=/root/autodl-tmp/HGA/bin/python
CFG=configs/conflict_stress_cost_armW_nopsc.yaml
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=${GPU}
say() { echo "[$(date +%H:%M:%S)] armW_s${SEED}: $*"; }

mkdir -p "$ROOT" outputs/dumps outputs/bench
rm -rf "$ROOT/ckpt" "$ROOT/logs"

say "train start gpu=$GPU"
$PY -u experiments/train_psc.py \
    --config "$CFG" --algo gat_ppo --coordinator learned \
    --seed "$SEED" --iters 300 --device cuda \
    --env-seed 3000001 --no-psc \
    --pretrained-encoder "outputs/armF_pt_h64_seed${SEED}/encoder.pt" \
    --log-dir "$ROOT/logs" --checkpoint-dir "$ROOT/ckpt" \
    > "$ROOT/train.log" 2>&1
say "train done rc=$?"

CKD=$(ls -d "$ROOT"/ckpt/*/ 2>/dev/null | head -1)
if [ -z "$CKD" ]; then say "NO CKPT DIR"; exit 1; fi
RAW=$(ls "$CKD"*iter0300.pt 2>/dev/null | head -1)
if [ -z "$RAW" ]; then say "NO iter0300"; exit 1; fi

say "swa3"
$PY experiments/avg_ckpt.py --ckpt-dir "$CKD" --pattern "*_iter*.pt" --last 3 \
    --out "${CKD}swa3_iter0300.pt" >> "$ROOT/train.log" 2>&1
SWA="${CKD}swa3_iter0300.pt"

say "eval raw"
DSH_COST_DUMP="outputs/dumps/armW_nopsc_seed${SEED}_iter0300.json" \
  $PY -u experiments/evaluate_paper.py --method learned_ia --checkpoint "$RAW" \
     --config "$CFG" --episodes 200 --test-seed 2000003 --device cuda \
     --output-dir "$ROOT/eval_iter0300" > "$ROOT/eval_raw.log" 2>&1
say "eval raw rc=$?"

say "eval swa3"
DSH_COST_DUMP="outputs/dumps/armW_nopsc_seed${SEED}_swa3.json" \
  $PY -u experiments/evaluate_paper.py --method learned_ia --checkpoint "$SWA" \
     --config "$CFG" --episodes 200 --test-seed 2000003 --device cuda \
     --output-dir "$ROOT/eval_swa3" > "$ROOT/eval_swa3.log" 2>&1
say "eval swa3 rc=$?"
say "ALL DONE"
