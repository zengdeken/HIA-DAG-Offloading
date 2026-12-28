#!/usr/bin/env bash
set -euo pipefail
CONFIG="${1:-configs/conflict_stress_cost_stable.yaml}"
OUT="${S2S_OUT_ROOT:-outputs/strong_baselines_v1/s2s_drl/formal300}"
EVAL_OUT="${OUT}/eval_main"

for seed in 0 1 2 3 4; do
  echo "===== S2S-DRL-MEC held-out | train seed=${seed} ====="
  python experiments/evaluate_strong_baseline.py \
    --baseline s2s_drl \
    --checkpoint "${OUT}/checkpoints/s2s_drl_seed${seed}/s2s_drl_seed${seed}_iter0300.pt" \
    --config "${CONFIG}" \
    --episodes 200 \
    --test-seed 2000003 \
    --device cuda \
    --output-dir "${EVAL_OUT}"
done
