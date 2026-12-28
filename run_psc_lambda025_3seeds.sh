#!/usr/bin/env bash
set -e

for seed in 0 1 2; do
  echo "=========================================="
  echo "PSC lambda=0.25 | seed=${seed}"
  echo "=========================================="
  python experiments/train_psc.py     --config configs/conflict_stress_cost_psc025.yaml     --algo gat_ppo     --coordinator learned     --iters 100     --rollout-episodes 8     --eval-every 10     --eval-episodes 10     --seed ${seed}     --device auto
done
