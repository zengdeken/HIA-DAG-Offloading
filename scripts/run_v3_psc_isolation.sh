#!/usr/bin/env bash
# ============================================================================
# v3-generation PSC isolation experiments (closes review blocker R3-M2)
#
# Arm A: v3_nopsc   -- entire Full-v3 stack (joint arbitration + adaptive
#                      scale-balanced fusion), PSC removed via --no-psc.
#                      NOTE: train_psc.py drops the "_psc" run-name suffix when
#                      PSC is off, and evaluate_paper.py validates
#                      psc.enabled accordingly, so this arm must be evaluated
#                      with --method learned_ia (the v3 coordinator is still
#                      built because the checkpoint carries fusion_mode).
# Arm B: v3_posthoc -- entire Full-v3 stack, post-hoc layer-block release
#                      (MARLM-SR style). Evaluated with --method full.
#
# Held fixed across both arms and against Full-v3-fixed:
#   env, reward.train_signal=neg_cost, PPO budget 300 iters x 16 rollouts,
#   seeds {0..4}, checkpoint iter0300, eval 200 held-out @ test_seed 2000003.
#
# Usage:  nohup bash scripts/run_v3_psc_isolation.sh > /dev/null 2>&1 &
# ============================================================================
set -u
cd /root/autodl-tmp/phase4-revised
PY=/root/autodl-tmp/HGA/bin/python
LOG=outputs/v3_psc_isolation_$(date +%Y%m%d_%H%M%S).log

echo "START $(date '+%F %T')" >> "$LOG"
nvidia-smi --query-gpu=name,memory.used --format=csv >> "$LOG" 2>&1

train_arm () {
  local arm="$1" cfg="$2" extra="$3"
  for s in 0 1 2 3 4; do
    echo "== TRAIN ${arm} seed${s} $(date '+%F %T') ==" >> "$LOG"
    $PY experiments/train_psc.py \
      --config "$cfg" \
      --algo gat_ppo --coordinator learned --seed "$s" --iters 300 \
      $extra \
      --log-dir "outputs/v3${arm}_seed${s}/logs" \
      --checkpoint-dir "outputs/v3${arm}_seed${s}/checkpoints" >> "$LOG" 2>&1 \
      || { echo "FAIL train ${arm} seed${s}" >> "$LOG"; return 1; }
    echo "== TRAIN ${arm} seed${s} done $(date '+%F %T') ==" >> "$LOG"
  done
}

train_arm "_nopsc"   configs/conflict_stress_cost_full_v3_nopsc.yaml   "--no-psc" || exit 1
train_arm "_posthoc" configs/conflict_stress_cost_full_v3_posthoc.yaml ""         || exit 1

echo "TRAINING ALL DONE $(date '+%F %T')" >> "$LOG"

# ------------------------------------------------------------------- eval ---
# Frozen protocol: 200 held-out scenarios, test_seed=2000003, greedy, iter0300.
for s in 0 1 2 3 4; do
  echo "== EVAL nopsc seed${s} $(date '+%F %T') ==" >> "$LOG"
  $PY experiments/evaluate_paper.py --method learned_ia \
    --checkpoint "outputs/v3_nopsc_seed${s}/checkpoints/gat_ppo_learned_ia_seed${s}/gat_ppo_learned_ia_seed${s}_iter0300.pt" \
    --episodes 200 --test-seed 2000003 \
    --output-dir outputs/paper_eval_v3_nopsc >> "$LOG" 2>&1 \
    || echo "FAIL eval nopsc seed${s}" >> "$LOG"
done

for s in 0 1 2 3 4; do
  echo "== EVAL posthoc seed${s} $(date '+%F %T') ==" >> "$LOG"
  $PY experiments/evaluate_paper.py --method full \
    --checkpoint "outputs/v3_posthoc_seed${s}/checkpoints/gat_ppo_learned_ia_psc_seed${s}/gat_ppo_learned_ia_psc_seed${s}_iter0300.pt" \
    --episodes 200 --test-seed 2000003 \
    --output-dir outputs/paper_eval_v3_posthoc >> "$LOG" 2>&1 \
    || echo "FAIL eval posthoc seed${s}" >> "$LOG"
done

echo "ALL DONE $(date '+%F %T')" >> "$LOG"
