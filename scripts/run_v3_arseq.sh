#!/usr/bin/env bash
# ============================================================================
# Autoregressive-Seq baseline (the null model for intention-arbitration).
#
# Purpose: answer the strongest attack on C1 -- "sequential joint arbitration
# is just an autoregressive decoder with a capacity mask".  This arm keeps the
# actor, the DAG-aware order, the capacity mask, provisional same-epoch
# capacity accounting, PSC (lambda=0.5), the PPO budget and the seeds, and
# removes ONLY the learned coordinator score head
# (residual_scale=0, prior_weight=1, intention_anchor=0, fusion=fixed_scale).
# Verified numerically: per-row scores == actor logits exactly (max diff 0.0).
#
# Usage: nohup bash scripts/run_v3_arseq.sh > /dev/null 2>&1 &
# ============================================================================
set -u
cd /root/autodl-tmp/phase4-revised
PY=/root/autodl-tmp/HGA/bin/python
LOG=outputs/v3_arseq_$(date +%Y%m%d_%H%M%S).log

echo "START $(date '+%F %T')" >> "$LOG"
nvidia-smi --query-gpu=name,memory.used --format=csv >> "$LOG" 2>&1

CFG=configs/conflict_stress_cost_full_v3_arseq.yaml

for s in 0 1 2 3 4; do
  echo "== TRAIN arseq seed${s} $(date '+%F %T') ==" >> "$LOG"
  $PY experiments/train_psc.py \
    --config "$CFG" \
    --algo gat_ppo --coordinator learned --seed "$s" --iters 300 \
    --log-dir "outputs/v3_arseq_seed${s}/logs" \
    --checkpoint-dir "outputs/v3_arseq_seed${s}/checkpoints" >> "$LOG" 2>&1 \
    || { echo "FAIL train arseq seed${s}" >> "$LOG"; exit 1; }
  echo "== TRAIN arseq seed${s} done $(date '+%F %T') ==" >> "$LOG"
done

echo "TRAINING DONE $(date '+%F %T')" >> "$LOG"

# Frozen protocol: 200 held-out scenarios, test_seed=2000003, greedy, iter0300.
# PSC is enabled in this arm, so --method full is the correct validator.
for s in 0 1 2 3 4; do
  echo "== EVAL arseq seed${s} $(date '+%F %T') ==" >> "$LOG"
  $PY experiments/evaluate_paper.py --method full \
    --checkpoint "outputs/v3_arseq_seed${s}/checkpoints/gat_ppo_learned_ia_psc_seed${s}/gat_ppo_learned_ia_psc_seed${s}_iter0300.pt" \
    --episodes 200 --test-seed 2000003 \
    --output-dir outputs/paper_eval_v3_arseq >> "$LOG" 2>&1 \
    || echo "FAIL eval arseq seed${s}" >> "$LOG"
done

echo "ALL DONE $(date '+%F %T')" >> "$LOG"
