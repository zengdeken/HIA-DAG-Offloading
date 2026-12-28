#!/bin/bash
cd /root/autodl-tmp/phase4-revised
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
PY=/root/autodl-tmp/HGA/bin/python
LOG=outputs/today.log
say(){ echo "[$(date +%H:%M:%S)] $*" >> $LOG; }
GPUDEV=1
LANE=laneB2

train_run(){
  local TAG=$1 S=$2 CFG=$3 PT=$4
  local ROOT=outputs/$TAG
  rm -rf $ROOT/ckpt $ROOT/logs
  mkdir -p $ROOT
  local PTA=""
  if [ -n "$PT" ]; then PTA="--pretrained-encoder $PT"; fi
  say "$LANE: $TAG train start (gpu$GPUDEV)"
  CUDA_VISIBLE_DEVICES=$GPUDEV $PY -u experiments/train_psc.py --config $CFG --algo gat_ppo --coordinator learned \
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
say "laneB2 start: armQ s1 -> armQ s3 (gpu1)"
train_run armQ_jointenc_seed1 1 configs/conflict_stress_cost_armQ_jointenc.yaml outputs/armF_pt_h64_seed1/encoder.pt
eval_run armQ_jointenc_seed1
train_run armQ_jointenc_seed3 3 configs/conflict_stress_cost_armQ_jointenc.yaml outputs/armF_pt_h64_seed3/encoder.pt
eval_run armQ_jointenc_seed3
say "laneB2 ALL DONE"