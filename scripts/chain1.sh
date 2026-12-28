#!/bin/bash
cd /root/autodl-tmp/phase4-revised
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 NUMEXPR_NUM_THREADS=6
PY=/root/autodl-tmp/HGA/bin/python
LOG=outputs/today.log
say(){ echo "[$(date +%H:%M:%S)] $*" >> $LOG; }
GPUDEV=1

train_run(){
  local TAG=$1 S=$2 CFG=$3 PT=$4
  local ROOT=outputs/$TAG
  rm -rf $ROOT/ckpt $ROOT/logs
  local PTA=""
  if [ -n "$PT" ]; then PTA="--pretrained-encoder $PT"; fi
  CUDA_VISIBLE_DEVICES=$GPUDEV $PY -u experiments/train_psc.py --config $CFG --algo gat_ppo --coordinator learned \
    --seed $S --env-seed 3000001 --iters 300 --device cuda $PTA \
    --log-dir $ROOT/logs --checkpoint-dir $ROOT/ckpt > $ROOT/train.log 2>&1
  say "$TAG train done"
}

eval_run(){
  local TAG=$1
  local ROOT=outputs/$TAG
  local D=$(ls -d $ROOT/ckpt/*/ | head -1)
  local BASE=$(basename $D)
  $PY experiments/avg_ckpt.py --ckpt-dir $D --pattern "*_iter*.pt" --last 3 --out $D/swa3_iter0300.pt >> $LOG 2>&1
  DSH_COST_DUMP=outputs/dumps/${TAG}_iter0300.json $PY experiments/evaluate_paper.py --method full \
    --checkpoint $D/${BASE}_iter0300.pt --episodes 200 --test-seed 2000003 \
    --output-dir $ROOT/eval_iter0300 >> $LOG 2>&1
  DSH_COST_DUMP=outputs/dumps/${TAG}_swa3.json $PY experiments/evaluate_paper.py --method full \
    --checkpoint $D/swa3_iter0300.pt --episodes 200 --test-seed 2000003 \
    --output-dir $ROOT/eval_swa3 >> $LOG 2>&1
  say "$TAG eval done"
}
while pgrep -f "bash scripts/armQ1.sh" > /dev/null 2>&1; do sleep 30; done
say "chain1 start (armR s1 -> armQ s3 -> armQ s4)"
mkdir -p outputs/armR_pt_h128_seed1
CUDA_VISIBLE_DEVICES=$GPUDEV $PY experiments/pretrain_encoder.py --config configs/conflict_stress_cost_armR_jointenc_h128l3.yaml \
  --graphs 200 --epochs 50 --lr 1e-3 --seed 1 --device cuda --out outputs/armR_pt_h128_seed1/encoder.pt >> $LOG 2>&1
say "chain1 armR pretrain done"
train_run armR_jointenc_h128l3_seed1 1 configs/conflict_stress_cost_armR_jointenc_h128l3.yaml outputs/armR_pt_h128_seed1/encoder.pt
eval_run armR_jointenc_h128l3_seed1
train_run armQ_jointenc_seed3 3 configs/conflict_stress_cost_armQ_jointenc.yaml outputs/armF_pt_h64_seed3/encoder.pt
eval_run armQ_jointenc_seed3
train_run armQ_jointenc_seed4 4 configs/conflict_stress_cost_armQ_jointenc.yaml outputs/armF_pt_h64_seed4/encoder.pt
eval_run armQ_jointenc_seed4
say "chain1 ALL DONE"