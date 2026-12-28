#!/usr/bin/env bash
set -euo pipefail
CONFIG="${1:-configs/conflict_stress_cost_stable.yaml}"
OUT="${S2S_OUT_ROOT:-outputs/strong_baselines_v1/s2s_drl/formal300}"

python experiments/evaluate_strong_baseline.py \
  --baseline s2s_drl \
  --checkpoint "${OUT}/checkpoints/s2s_drl_seed0/s2s_drl_seed0_iter0300.pt" \
  --config "${CONFIG}" \
  --episodes 20 \
  --test-seed 1000003 \
  --device cuda \
  --output-dir "${OUT}/eval_reproduction"
