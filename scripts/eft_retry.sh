#!/usr/bin/env bash
# EFT retry: waits for the E1 batch to finish, then trains all 5 EFT seeds.
set -u
cd /root/autodl-tmp/phase4-revised
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
PY=/root/autodl-tmp/HGA/bin/python
LOG=outputs/overnight_eft_e1.log
say(){ echo "[$(date +%H:%M:%S)] $*" >> $LOG; }

# wait for the running batch to reach its E1 completion marker
while ! grep -q BATCH_ALL_DONE $LOG 2>/dev/null; do sleep 120; done
say "EFT_RETRY: starting after BATCH_ALL_DONE"

for S in 0 1 2 3 4; do
  ROOT=outputs/strong_baselines_v2/dtodrl/eft/seed${S}_eftreward
  say "EFT-R seed$S: start"
  if [ $S -le 3 ]; then
    $PY -u experiments/train_dtodrl.py       --config configs/conflict_stress_cost_stable.yaml --seed $S       --iters 300 --rollout-episodes 16 --eval-every 10 --eval-episodes 20       --checkpoint-every 25 --reward eft --device cuda       --skip-pretrain       --resume $ROOT/checkpoints/dtodrl_seed${S}_iter0100.pt       --output-root $ROOT > $ROOT/resume_100_300.log 2>&1
  else
    $PY -u experiments/train_dtodrl.py       --config configs/conflict_stress_cost_stable.yaml --seed $S       --iters 300 --rollout-episodes 16 --eval-every 10 --eval-episodes 20       --checkpoint-every 25 --pretrain-graphs 200 --pretrain-epochs 50       --reward eft --device cuda       --output-root $ROOT > $ROOT/train.log 2>&1
  fi
  say "EFT-R seed$S: train rc=$?"
  CK=$(find $ROOT/checkpoints -name '*iter0300.pt' | head -1)
  if [ -z "$CK" ]; then say "EFT-R seed$S: NO iter0300"; continue; fi
  DSH_COST_DUMP=outputs/dumps/dtodrl_eft_seed${S}_iter0300.json     $PY experiments/eval_dtodrl.py     --config configs/conflict_stress_cost_stable.yaml     --checkpoint $CK --episodes 200 --device cuda     --output-dir $ROOT/eval_iter0300 > $ROOT/eval.log 2>&1
  say "EFT-R seed$S: eval done: $(grep -o 'cost=[0-9.]*' $ROOT/eval.log | head -1)"
done
say "EFT_RETRY_ALL_DONE"
