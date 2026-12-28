#!/usr/bin/env bash
# Extra S2S-DRL training seeds 5/6/7 (formal300 protocol, parallel).
# Purpose: push the seed-level paired comparison vs Full-v3 to significance
# (currently 4/5 seeds, t=-1.48). Runs train + frozen 200-episode eval.
set -euo pipefail
PY=/root/autodl-tmp/HGA/bin/python
cd /root/autodl-tmp/phase4-revised
export OMP_NUM_THREADS=16
CONFIG=configs/conflict_stress_cost_stable.yaml
OUT=outputs/strong_baselines_v1/s2s_drl/formal300_extra
mkdir -p "${OUT}/terminal_logs"

run_one() {
  local seed=$1
  "${PY}" experiments/train_strong_baseline.py \
    --baseline s2s_drl \
    --config "${CONFIG}" \
    --seed "${seed}" \
    --iters 300 \
    --rollout-episodes 16 \
    --eval-every 10 \
    --eval-episodes 20 \
    --checkpoint-every 25 \
    --device cuda \
    --output-root "${OUT}" \
    > "${OUT}/terminal_logs/s2s_drl_seed${seed}.log" 2>&1
  "${PY}" experiments/evaluate_strong_baseline.py \
    --baseline s2s_drl \
    --checkpoint "${OUT}/checkpoints/s2s_drl_seed${seed}/s2s_drl_seed${seed}_iter0300.pt" \
    --config "${CONFIG}" \
    --episodes 200 \
    --test-seed 2000003 \
    --device cuda \
    --output-dir "${OUT}/eval_main" \
    >> "${OUT}/terminal_logs/s2s_drl_seed${seed}.log" 2>&1
  echo "seed ${seed} DONE $(date)" >> "${OUT}/terminal_logs/progress.txt"
}

for seed in 5 6 7; do
  run_one "$seed" &
done
wait
echo "ALL DONE $(date)" >> "${OUT}/terminal_logs/progress.txt"
