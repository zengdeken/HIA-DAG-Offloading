#!/usr/bin/env bash
# armX: 5 seeds, local-pressure arm, full armT protocol (pretrained encoder,
# 300 iters, SWA3 + raw dual eval, frozen 200-ep protocol, cost dumps).
set -u
cd /root/autodl-tmp/phase4-revised
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
PY=/root/autodl-tmp/HGA/bin/python
CFG=configs/conflict_stress_cost_armX_localpress.yaml
LOG=outputs/overnight_armX.log
say(){ echo "[$(date +%H:%M:%S)] $*" >> $LOG; }

for S in 0 1 2 3 4; do
  TAG=armX_localpress_seed${S}
  ROOT=outputs/$TAG
  say "armX seed$S: start"
  rm -rf $ROOT; mkdir -p $ROOT
  $PY -u experiments/train_psc.py --config $CFG --algo gat_ppo --coordinator learned     --seed $S --env-seed 3000001 --iters 300 --device cuda     --pretrained-encoder outputs/armF_pt_h64_seed${S}/encoder.pt     --log-dir $ROOT/logs --checkpoint-dir $ROOT/ckpt > $ROOT/train.log 2>&1
  say "armX seed$S: train rc=$?"
  D=$(ls -d $ROOT/ckpt/*/ 2>/dev/null | head -1)
  if [ -z "$D" ]; then say "armX seed$S: NO CKPT"; continue; fi
  BASE=$(basename $D)
  $PY experiments/avg_ckpt.py --ckpt-dir $D --pattern "*_iter*.pt" --last 3     --out $D/swa3_iter0300.pt >> $LOG 2>&1
  DSH_COST_DUMP=outputs/dumps/${TAG}_iter0300.json $PY experiments/evaluate_paper.py     --method full --checkpoint $D/${BASE}_iter0300.pt --episodes 200 --test-seed 2000003     --output-dir $ROOT/eval_iter0300 > $ROOT/eval_iter.log 2>&1
  DSH_COST_DUMP=outputs/dumps/${TAG}_swa3.json $PY experiments/evaluate_paper.py     --method full --checkpoint $D/swa3_iter0300.pt --episodes 200 --test-seed 2000003     --output-dir $ROOT/eval_swa3 > $ROOT/eval_swa.log 2>&1
  say "armX seed$S: eval done"
done
say "ARMX_ALL_DONE"
