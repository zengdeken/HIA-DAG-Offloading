#!/bin/bash
cd /root/autodl-tmp/phase4-revised
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
PY=/root/autodl-tmp/HGA/bin/python
LOG=outputs/today.log
say(){ echo "[$(date +%H:%M:%S)] $*" >> $LOG; }

train_run(){
  local TAG=$1 S=$2 CFG=$3 PT=$4 GD=$5
  local ROOT=outputs/$TAG
  rm -rf $ROOT/ckpt $ROOT/logs
  mkdir -p $ROOT
  local PTA=""
  if [ -n "$PT" ]; then PTA="--pretrained-encoder $PT"; fi
  say "LANE: $TAG train start (gpu$GD)"
  CUDA_VISIBLE_DEVICES=$GD $PY -u experiments/train_psc.py --config $CFG --algo gat_ppo --coordinator learned \
    --seed $S --env-seed 3000001 --iters 300 --device cuda $PTA \
    --log-dir $ROOT/logs --checkpoint-dir $ROOT/ckpt > $ROOT/train.log 2>&1
  say "LANE: $TAG train done rc=$?"
}

eval_run(){
  local TAG=$1
  local ROOT=outputs/$TAG
  local D=$(ls -d $ROOT/ckpt/*/ 2>/dev/null | head -1)
  if [ -z "$D" ]; then say "LANE: $TAG NO CKPT DIR, eval skipped"; return 1; fi
  local BASE=$(basename $D)
  say "LANE: $TAG eval from $D"
  $PY experiments/avg_ckpt.py --ckpt-dir $D --pattern "*_iter*.pt" --last 3 --out $D/swa3_iter0300.pt >> $LOG 2>&1
  DSH_COST_DUMP=outputs/dumps/${TAG}_iter0300.json $PY experiments/evaluate_paper.py --method full \
    --checkpoint $D/${BASE}_iter0300.pt --episodes 200 --test-seed 2000003 \
    --output-dir $ROOT/eval_iter0300 >> $LOG 2>&1
  DSH_COST_DUMP=outputs/dumps/${TAG}_swa3.json $PY experiments/evaluate_paper.py --method full \
    --checkpoint $D/swa3_iter0300.pt --episodes 200 --test-seed 2000003 \
    --output-dir $ROOT/eval_swa3 >> $LOG 2>&1
  say "LANE: $TAG eval done (iter0300 + swa3)"
}

case "$1" in
  S0)
    say "laneS start: armS s0 (gpu0)"
    train_run armS_score128_seed0 0 configs/conflict_stress_cost_armS_score128.yaml outputs/armF_pt_h64_seed0/encoder.pt 0
    eval_run armS_score128_seed0
    say "laneS armS s0 ALL DONE"
    ;;
  T0)
    # wait for armR s0 to release gpu1
    while pgrep -f "armR_jointenc_h128l3_seed0" > /dev/null 2>&1; do sleep 60; done
    say "laneT start: armT s0 (gpu1)"
    train_run armT_score128x3_seed0 0 configs/conflict_stress_cost_armT_score128x3.yaml outputs/armF_pt_h64_seed0/encoder.pt 1
    eval_run armT_score128x3_seed0
    say "laneT armT s0 ALL DONE"
    ;;
esac
