#!/usr/bin/env bash
set -euo pipefail
CONFIG="${1:-configs/conflict_stress_cost_stable.yaml}"
OUT="${S2S_OUT_ROOT:-outputs/strong_baselines_v1/s2s_drl_smoke}"

python -m py_compile baselines/strong/s2s_drl.py \
  experiments/train_strong_baseline.py experiments/evaluate_strong_baseline.py
pytest -q tests/test_s2s_drl_baseline.py

python experiments/audit_strong_baseline.py --config "${CONFIG}" --seed 0 --iters 20 --rollout-episodes 16 --eval-every 10 --eval-episodes 20 --checkpoint-every 10 --output "${OUT}/fairness_audit_seed0.json"

python experiments/train_strong_baseline.py \
  --baseline s2s_drl \
  --config "${CONFIG}" \
  --seed 0 \
  --iters 20 \
  --rollout-episodes 16 \
  --eval-every 10 \
  --eval-episodes 20 \
  --checkpoint-every 10 \
  --device cuda \
  --output-root "${OUT}"

python experiments/evaluate_strong_baseline.py \
  --baseline s2s_drl \
  --checkpoint "${OUT}/checkpoints/s2s_drl_seed0/s2s_drl_seed0_iter0020.pt" \
  --config "${CONFIG}" \
  --episodes 20 \
  --test-seed 1000003 \
  --device cuda \
  --output-dir "${OUT}/eval_smoke"
