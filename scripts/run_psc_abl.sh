#!/usr/bin/env bash
# PSC internal ablations: Layer-only and MLP-RGD, 3 seeds each, 300 iters.
set -u
cd /root/autodl-tmp/phase4-revised
PY=/root/autodl-tmp/HGA/bin/python
LOG=outputs/psc_abl_train_20260929.log

for v in layeronly mlprgd; do
  for s in 0 1 2; do
    echo "== ${v} seed${s} start $(date +%H:%M:%S) ==" >> $LOG
    $PY experiments/train_psc.py \
      --config configs/conflict_stress_cost_full_v3_${v}.yaml \
      --algo gat_ppo --coordinator learned --seed $s --iters 300 \
      --log-dir outputs/abl_${v}_seed${s}/logs \
      --checkpoint-dir outputs/abl_${v}_seed${s}/checkpoints >> $LOG 2>&1 \
      || { echo "FAIL ${v} seed${s}" >> $LOG; exit 1; }
    echo "== ${v} seed${s} done $(date +%H:%M:%S) ==" >> $LOG
  done
done
echo "ABL TRAINING ALL DONE $(date +%H:%M:%S)" >> $LOG

# frozen eval: 6 checkpoints (distinct output dirs per variant)
for v in layeronly mlprgd; do
  for s in 0 1 2; do
    $PY experiments/evaluate_paper.py --method full \
      --checkpoint outputs/abl_${v}_seed${s}/checkpoints/gat_ppo_learned_ia_psc_seed${s}/gat_ppo_learned_ia_psc_seed${s}_iter0300.pt \
      --episodes 200 --test-seed 2000003 \
      --output-dir outputs/paper_eval_abl_${v} >> $LOG 2>&1
  done
done
echo "ABL EVAL DONE $(date +%H:%M:%S)" >> $LOG
