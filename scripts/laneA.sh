#!/bin/bash
cd /root/autodl-tmp/phase4-revised
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
PY=/root/autodl-tmp/HGA/bin/python
LOG=outputs/today.log
say(){ echo "[$(date +%H:%M:%S)] $*" >> $LOG; }
GPUDEV=0
LANE=laneA

train_run(){
  local TAG=$1 S=$2 CFG=$3 PT=$4
  local ROOT=outputs/$TAG
  rm -rf $ROOT/ckpt $ROOT/logs
  local PTA=""
  if [ -n "$PT" ]; then PTA="--pretrained-encoder $PT"; fi
  say "$LANE: $TAG train start (gpu$GPUDEV)"
  CUDA_VISIBLE_DEVICES=$GPUDEV $PY -u experiments/train_psc.py --config $CFG --algo gat_ppo --coordinator learned \
    --seed $S --env-seed 3000001 --iters 300 --device cuda $PTA \
    --log-dir $ROOT/logs --checkpoint-dir $ROOT/ckpt > $ROOT/train.log 2>&1
  say "$LANE: $TAG train done"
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
  say "$LANE: $TAG eval done (iter0300 + swa3)"
}
while kill -0 2941 2>/dev/null; do sleep 20; done
say "laneA: seed2 finished"
D=outputs/armP_grad_envseed_seed2/ckpt/gat_ppo_learned_ia_psc_seed2_pt
$PY experiments/avg_ckpt.py --ckpt-dir $D --pattern "*_iter*.pt" --last 3 --out $D/swa3_iter0300.pt >> $LOG 2>&1
DSH_COST_DUMP=outputs/dumps/armP_s2_iter0300.json $PY experiments/evaluate_paper.py --method full \
  --checkpoint $D/gat_ppo_learned_ia_psc_seed2_pt_iter0300.pt --episodes 200 --test-seed 2000003 \
  --output-dir outputs/armP_grad_envseed_seed2/eval_iter0300 >> $LOG 2>&1
DSH_COST_DUMP=outputs/dumps/armP_s2_swa3.json $PY experiments/evaluate_paper.py --method full \
  --checkpoint $D/swa3_iter0300.pt --episodes 200 --test-seed 2000003 \
  --output-dir outputs/armP_grad_envseed_seed2/eval_swa3 >> $LOG 2>&1
say "laneA: seed2 eval done"
train_run armQ_jointenc_seed0 0 configs/conflict_stress_cost_armQ_jointenc.yaml outputs/armF_pt_h64_seed0/encoder.pt
eval_run armQ_jointenc_seed0
train_run armQ_jointenc_seed2 2 configs/conflict_stress_cost_armQ_jointenc.yaml outputs/armF_pt_h64_seed2/encoder.pt
eval_run armQ_jointenc_seed2
say "laneA ALL DONE"