#!/usr/bin/env bash
# Run remaining DTODRL seeds 2,3,4 in parallel (each on its own GPU context is
# not needed at this model size; CPU contention is the bottleneck, and the
# GPU has 32 GB free).  Seed 0/1 are already done by the serial driver.
set -euo pipefail
CONFIG="${1:-configs/conflict_stress_cost_stable.yaml}"
OUT="${DTODRL_OUT_ROOT:-outputs/strong_baselines_v1/dtodrl/formal300}"
PY=/root/autodl-tmp/HGA/bin/python

for seed in 2 3 4; do
  if [[ -f "${OUT}/seed${seed}/final_summary.json" ]]; then
    echo "seed ${seed} already complete, skipping"
    continue
  fi
  echo "launching seed ${seed}"
  ${PY} experiments/train_dtodrl.py \
    --config "${CONFIG}" --seed "${seed}" --iters 300 \
    --rollout-episodes 16 --eval-every 10 --eval-episodes 20 \
    --checkpoint-every 25 --pretrain-graphs 200 --pretrain-epochs 50 \
    --device cuda --output-root "${OUT}" \
    >> "${OUT}/dtodrl_seed${seed}.log" 2>&1 &
done
wait
echo "SEEDS 2 3 4 DONE"
