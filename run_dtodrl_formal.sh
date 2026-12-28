#!/usr/bin/env bash
# Formal DTODRL run: 5 seeds x 300 iters, frozen protocol budget.
# Isolated output dir; never overwrites existing checkpoints.
set -euo pipefail
CONFIG="${1:-configs/conflict_stress_cost_stable.yaml}"
OUT="${DTODRL_OUT_ROOT:-outputs/strong_baselines_v1/dtodrl/formal300}"
PY=/root/autodl-tmp/HGA/bin/python
mkdir -p "${OUT}"

# Fixed GAT budget for every seed: 200 graphs x 50 epochs (paper Algorithm 1).
for seed in 0 1 2 3 4; do
  echo "===== DTODRL | seed=${seed} ====="
  ${PY} experiments/train_dtodrl.py \
    --config "${CONFIG}" \
    --seed "${seed}" \
    --iters 300 \
    --rollout-episodes 16 \
    --eval-every 10 \
    --eval-episodes 20 \
    --checkpoint-every 25 \
    --pretrain-graphs 200 \
    --pretrain-epochs 50 \
    --device cuda \
    --output-root "${OUT}" \
    >> "${OUT}/dtodrl_seed${seed}.log" 2>&1
  echo "seed ${seed} done (exit $?)"
done
echo "ALL SEEDS DONE"
