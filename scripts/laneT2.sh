#!/bin/bash
# laneT2.sh <SEED> <GPU>
# Runs armT (score head 128x3) then armS (score head 128x2) for that seed.
cd /root/autodl-tmp/phase4-revised
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
PY=/root/autodl-tmp/HGA/bin/python
LOG=outputs/today.log
say(){ echo "[$(date +%H:%M:%S)] $*" >> $LOG; }
S=$1
GD=$2
LANE="laneT2_s$S"

train_run(){
  local TAG=$1 CFG=$2 PT=$3
  local ROOT=outputs/$TAG
  rm -rf $ROOT/ckpt $ROOT/logs
  mkdir -p $ROOT
  local PTA=""
  if [ -n "$PT" ]; then PTA="--pretrained-encoder $PT"; fi
  say "$LANE: $TAG train start (gpu$GD)"
  CUDA_VISIBLE_DEVICES=$GD $PY -u experiments/train_psc.py --config $CFG --algo gat_ppo --coordinator learned \
    --seed $S --env-seed 3000001 --iters 300 --device cuda $PTA \
    --log-dir $ROOT/logs --checkpoint-dir $ROOT/ckpt > $ROOT/train.log 2>&1
  say "$LANE: $TAG train done rc=$?"
}

eval_run(){
  local TAG=$1
  local ROOT=outputs/$TAG
  local D=$(ls -d $ROOT/ckpt/*/ 2>/dev/null | head -1)
  if [ -z "$D" ]; then say "$LANE: $TAG NO CKPT DIR, eval skipped"; return 1; fi
  local BASE=$(basename $D)
  say "$LANE: $TAG eval from $D"
  $PY experiments/avg_ckpt.py --ckpt-dir $D --pattern "*_iter*.pt" --last 3 --out $D/swa3_iter0300.pt >> $LOG 2>&1
  DSH_COST_DUMP=outputs/dumps/${TAG}_iter0300.json $PY experiments/evaluate_paper.py --method full \
    --checkpoint $D/${BASE}_iter0300.pt --episodes 200 --test-seed 2000003 \
    --output-dir $ROOT/eval_iter0300 >> $LOG 2>&1
  DSH_COST_DUMP=outputs/dumps/${TAG}_swa3.json $PY experiments/evaluate_paper.py --method full \
    --checkpoint $D/swa3_iter0300.pt --episodes 200 --test-seed 2000003 \
    --output-dir $ROOT/eval_swa3 >> $LOG 2>&1
  say "$LANE: $TAG eval done (iter0300 + swa3)"
}

say "$LANE start: armT s$S -> armS s$S (gpu$GD)"
train_run armT_score128x3_seed$S configs/conflict_stress_cost_armT_score128x3.yaml outputs/armF_pt_h64_seed$S/encoder.pt
eval_run armT_score128x3_seed$S
train_run armS_score128_seed$S configs/conflict_stress_cost_armS_score128.yaml outputs/armF_pt_h64_seed$S/encoder.pt
eval_run armS_score128_seed$S
say "$LANE ALL DONE"
