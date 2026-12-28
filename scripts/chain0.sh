#!/bin/bash
cd /root/autodl-tmp/phase4-revised
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 NUMEXPR_NUM_THREADS=6
PY=/root/autodl-tmp/HGA/bin/python
LOG=outputs/today.log
say(){ echo "[$(date +%H:%M:%S)] $*" >> $LOG; }
GPUDEV=0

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
while pgrep -f "bash scripts/armQ0.sh" > /dev/null 2>&1; do sleep 30; done
say "chain0 start (armR s0 -> armP s4 -> armQ s2)"
mkdir -p outputs/armR_pt_h128_seed0
CUDA_VISIBLE_DEVICES=$GPUDEV $PY experiments/pretrain_encoder.py --config configs/conflict_stress_cost_armR_jointenc_h128l3.yaml \
  --graphs 200 --epochs 50 --lr 1e-3 --seed 0 --device cuda --out outputs/armR_pt_h128_seed0/encoder.pt >> $LOG 2>&1
say "chain0 armR pretrain done"
train_run armR_jointenc_h128l3_seed0 0 configs/conflict_stress_cost_armR_jointenc_h128l3.yaml outputs/armR_pt_h128_seed0/encoder.pt
eval_run armR_jointenc_h128l3_seed0
train_run armP_grad_envseed_seed4 4 configs/conflict_stress_cost_full_v3_dtodrl_sched_grad.yaml outputs/armF_pt_h64_seed4/encoder.pt
eval_run armP_grad_envseed_seed4
train_run armQ_jointenc_seed2 2 configs/conflict_stress_cost_armQ_jointenc.yaml outputs/armF_pt_h64_seed2/encoder.pt
eval_run armQ_jointenc_seed2
say "chain0 ALL DONE"