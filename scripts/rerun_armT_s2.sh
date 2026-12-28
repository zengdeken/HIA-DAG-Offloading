#!/bin/bash
# Replicate armT seed2 (the bad basin) into a fresh output dir.
# Waits for a free slot first so the 4 running armS seeds are not slowed down.
cd /root/autodl-tmp/phase4-revised
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
PY=/root/autodl-tmp/HGA/bin/python
LOG=outputs/today.log
say(){ echo "[$(date +%H:%M:%S)] $*" >> $LOG; }

TAG=armT_score128x3_seed2_rerun
CFG=configs/conflict_stress_cost_armT_score128x3.yaml
ROOT=outputs/$TAG
GD=0

say "rerun: waiting for a free training slot"
while [ "$(ps -eo args | grep -c '[t]rain_psc\.py')" -ge 4 ]; do sleep 60; done
say "rerun: slot free, starting $TAG"

rm -rf $ROOT/ckpt $ROOT/logs
mkdir -p $ROOT
CUDA_VISIBLE_DEVICES=$GD $PY -u experiments/train_psc.py --config $CFG --algo gat_ppo --coordinator learned \
  --seed 2 --env-seed 3000001 --iters 300 --device cuda \
  --pretrained-encoder outputs/armF_pt_h64_seed2/encoder.pt \
  --log-dir $ROOT/logs --checkpoint-dir $ROOT/ckpt > $ROOT/train.log 2>&1
say "rerun: $TAG train done rc=$?"

D=$(ls -d $ROOT/ckpt/*/ 2>/dev/null | head -1)
if [ -n "$D" ]; then
  BASE=$(basename $D)
  $PY experiments/avg_ckpt.py --ckpt-dir $D --pattern "*_iter*.pt" --last 3 --out $D/swa3_iter0300.pt >> $LOG 2>&1
  DSH_COST_DUMP=outputs/dumps/${TAG}_iter0300.json $PY experiments/evaluate_paper.py --method full \
    --checkpoint $D/${BASE}_iter0300.pt --episodes 200 --test-seed 2000003 \
    --output-dir $ROOT/eval_iter0300 >> $LOG 2>&1
  DSH_COST_DUMP=outputs/dumps/${TAG}_swa3.json $PY experiments/evaluate_paper.py --method full \
    --checkpoint $D/swa3_iter0300.pt --episodes 200 --test-seed 2000003 \
    --output-dir $ROOT/eval_swa3 >> $LOG 2>&1
  say "rerun: $TAG eval done (iter0300 + swa3)"
else
  say "rerun: $TAG NO CKPT"
fi
say "rerun: $TAG ALL DONE"
