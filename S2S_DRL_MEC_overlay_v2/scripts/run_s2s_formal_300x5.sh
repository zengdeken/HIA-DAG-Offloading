#!/usr/bin/env bash
set -euo pipefail
CONFIG="${1:-configs/conflict_stress_cost_stable.yaml}"
OUT="${S2S_OUT_ROOT:-outputs/strong_baselines_v1/s2s_drl/formal300}"
mkdir -p "${OUT}/terminal_logs"

python experiments/audit_strong_baseline.py --config "${CONFIG}" --seed 0 --iters 300 --rollout-episodes 16 --eval-every 10 --eval-episodes 20 --checkpoint-every 25 --output "${OUT}/fairness_audit_formal.json"

for seed in 0 1 2 3 4; do
  echo "===== S2S-DRL-MEC | seed=${seed} ====="
  python experiments/train_strong_baseline.py \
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
    2>&1 | tee "${OUT}/terminal_logs/s2s_drl_seed${seed}.log"
done
