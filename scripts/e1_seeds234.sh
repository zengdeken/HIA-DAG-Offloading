#!/usr/bin/env bash
# E1 seeds 2-4: wait for EFT_RETRY_ALL_DONE, then train the remaining seeds.
set -u
cd /root/autodl-tmp/phase4-revised
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
PY=/root/autodl-tmp/HGA/bin/python
LOG=outputs/overnight_eft_e1.log
say(){ echo "[$(date +%H:%M:%S)] $*" >> $LOG; }

while ! grep -q EFT_RETRY_ALL_DONE $LOG 2>/dev/null; do sleep 120; done
say "E1_234: starting after EFT_RETRY_ALL_DONE"

for S in 2 3 4; do
  TAG=E1_flat_seed${S}
  ROOT=outputs/$TAG
  say "E1 seed$S: start"
  rm -rf $ROOT; mkdir -p $ROOT
  $PY -u experiments/train_psc.py --config configs/conflict_stress_cost_E1_flat.yaml     --algo gat_ppo --coordinator learned     --seed $S --env-seed 3000001 --iters 300 --device cuda     --pretrained-encoder outputs/armF_pt_h64_seed${S}/encoder.pt     --log-dir $ROOT/logs --checkpoint-dir $ROOT/ckpt > $ROOT/train.log 2>&1
  say "E1 seed$S: train rc=$?"
  D=$(ls -d $ROOT/ckpt/*/ 2>/dev/null | head -1)
  if [ -z "$D" ]; then say "E1 seed$S: NO CKPT"; continue; fi
  BASE=$(basename $D)
  $PY experiments/avg_ckpt.py --ckpt-dir $D --pattern "*_iter*.pt" --last 3     --out $D/swa3_iter0300.pt >> $LOG 2>&1
  DSH_COST_DUMP=outputs/dumps/${TAG}_iter0300.json $PY experiments/evaluate_paper.py     --method full --checkpoint $D/${BASE}_iter0300.pt --episodes 200 --test-seed 2000003     --output-dir $ROOT/eval_iter0300 > $ROOT/eval_iter.log 2>&1
  DSH_COST_DUMP=outputs/dumps/${TAG}_swa3.json $PY experiments/evaluate_paper.py     --method full --checkpoint $D/swa3_iter0300.pt --episodes 200 --test-seed 2000003     --output-dir $ROOT/eval_swa3 > $ROOT/eval_swa.log 2>&1
  say "E1 seed$S: eval done"
done
say "E1_234_ALL_DONE"
say "TONIGHT_ALL_DONE"
