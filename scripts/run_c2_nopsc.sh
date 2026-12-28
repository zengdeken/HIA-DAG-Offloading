#!/usr/bin/env bash
# C2: armT structure with PSC fully disabled (--no-psc), one seed per invocation.
#   usage: bash scripts/run_c2_nopsc.sh <SEED> [GPU]
# Flow: train 300 iters -> SWA(3) -> eval iter0300 -> eval swa3 (both 200 eps, dump on)
set -u
SEED=${1:?usage: run_c2_nopsc.sh SEED [GPU]}
GPU=${2:-0}
PY=/root/autodl-tmp/HGA/bin/python
CFG=configs/conflict_stress_cost_armT_score128x3.yaml
ROOT=outputs/armX_nopsc_seed${SEED}
CKROOT=$ROOT/ckpt/gat_ppo_learned_ia_psc_seed${SEED}_pt

mkdir -p "$ROOT/logs" "$ROOT/ckpt" outputs/dumps
export CUDA_VISIBLE_DEVICES=$GPU
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-6}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-6}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-6}

say() { echo "[$(date +%H:%M:%S)] c2_s${SEED}(gpu${GPU}): $*"; }

say "train start (--no-psc, 300 iters)"
$PY -u experiments/train_psc.py \
  --config "$CFG" --algo gat_ppo --coordinator learned \
  --seed "$SEED" --iters 300 --device cuda --env-seed 3000001 --no-psc \
  --pretrained-encoder "outputs/armF_pt_h64_seed${SEED}/encoder.pt" \
  --log-dir "$ROOT/logs" --checkpoint-dir "$ROOT/ckpt" \
  > "$ROOT/train.log" 2>&1
say "train done rc=$?"

RAW=$CKROOT/gat_ppo_learned_ia_psc_seed${SEED}_pt_iter0300.pt
if [ ! -f "$RAW" ]; then
  say "MISSING $RAW  -> abort"
  exit 1
fi

say "eval iter0300 (200 eps)"
DSH_COST_DUMP="outputs/dumps/armX_nopsc_seed${SEED}_iter0300.json" \
  $PY -u experiments/evaluate_paper.py --method learned_ia \
  --checkpoint "$RAW" --episodes 200 --test-seed 2000003 \
  --output-dir "$ROOT/eval_iter0300" > "$ROOT/eval_raw.log" 2>&1
say "eval raw rc=$?"

say "swa3 averaging (iter 250/275/300)"
$PY experiments/avg_ckpt.py --ckpt-dir "$CKROOT" --pattern "*_iter*.pt" \
  --last 3 --out "$CKROOT/swa3_iter0300.pt" > "$ROOT/avg.log" 2>&1
say "avg rc=$?"

say "eval swa3 (200 eps)"
DSH_COST_DUMP="outputs/dumps/armX_nopsc_seed${SEED}_swa3.json" \
  $PY -u experiments/evaluate_paper.py --method learned_ia \
  --checkpoint "$CKROOT/swa3_iter0300.pt" --episodes 200 --test-seed 2000003 \
  --output-dir "$ROOT/eval_swa3" > "$ROOT/eval_swa.log" 2>&1
say "eval swa rc=$?"
say "ALL DONE seed $SEED"
