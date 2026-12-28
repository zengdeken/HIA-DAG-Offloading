#!/usr/bin/env bash
# Overnight batch: (A) DTODRL-EFT native-objective arm to 300 iters + frozen eval
#                 (B) E1 flat ablation (prior_weight=0, anchor=0), 2 seeds, FULL protocol
set -u
cd /root/autodl-tmp/phase4-revised
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
PY=/root/autodl-tmp/HGA/bin/python
LOG=outputs/overnight_eft_e1.log
say(){ echo "[$(date +%H:%M:%S)] $*" >> $LOG; }

# ---------- A: EFT arm ----------
for S in 0 1 2 3 4; do
  ROOT=outputs/strong_baselines_v2/dtodrl/eft/seed${S}_eftreward
  say "EFT seed$S: start"
  if [ $S -le 3 ]; then
    # resume from iter0100; skip pretrain (encoder already pretrained)
    $PY -u experiments/train_dtodrl.py       --config configs/conflict_stress_cost_stable.yaml --seed $S       --iters 300 --rollout-episodes 16 --eval-every 10 --eval-episodes 20       --checkpoint-every 25 --reward eft --device cuda       --skip-pretrain       --resume $ROOT/checkpoints/dtodrl_seed${S}_iter0100.pt       --output-root $ROOT > $ROOT/resume_100_300.log 2>&1
  else
    $PY -u experiments/train_dtodrl.py       --config configs/conflict_stress_cost_stable.yaml --seed $S       --iters 300 --rollout-episodes 16 --eval-every 10 --eval-episodes 20       --checkpoint-every 25 --pretrain-graphs 200 --pretrain-epochs 50       --reward eft --device cuda       --output-root $ROOT > $ROOT/train.log 2>&1
  fi
  say "EFT seed$S: train rc=$?"
  CK=$(find $ROOT/checkpoints -name '*iter0300.pt' | head -1)
  if [ -z "$CK" ]; then say "EFT seed$S: NO iter0300"; continue; fi
  DSH_COST_DUMP=outputs/dumps/dtodrl_eft_seed${S}_iter0300.json     $PY experiments/eval_dtodrl.py     --config configs/conflict_stress_cost_stable.yaml     --checkpoint $CK --episodes 200 --device cuda     --output-dir $ROOT/eval_iter0300 > $ROOT/eval.log 2>&1
  say "EFT seed$S: eval done: $(grep -o 'cost=[0-9.]*' $ROOT/eval.log | head -1)"
done
say "EFT_ALL_DONE"

# ---------- B: E1 flat ablation (full protocol, 2 seeds) ----------
cat > configs/conflict_stress_cost_E1_flat.yaml << 'YAML'
# E1 flat ablation: no intention stage in decision or gradient.
# prior_weight 0 and anchor 0 remove the actor branch from the arbitration
# score entirely; the coordinator score alone decides.
inherit: conflict_stress_cost_armT_score128x3.yaml

ia:
  prior_weight_start: 0.0
  prior_weight_end: 0.0
  intention_anchor: 0.0
YAML
for S in 0 1; do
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
say "E1_ALL_DONE"
say "BATCH_ALL_DONE"
