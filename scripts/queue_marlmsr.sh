#!/usr/bin/env bash
# Queue MARLM-SR-MEC 5-seed training behind the running MAPPO job.
# Usage: nohup bash scripts/queue_marlmsr.sh <mappo_pid> > log 2>&1 &
set -u
MAPPO_PID="$1"

while kill -0 "$MAPPO_PID" 2>/dev/null; do
  sleep 120
done

cd /root/autodl-tmp/phase4-revised
for s in 0 1 2 3 4; do
  /root/autodl-tmp/HGA/bin/python experiments/train_psc.py \
    --config configs/conflict_stress_cost_marlmsr.yaml \
    --algo gat_ppo --coordinator none --seed "$s" --iters 300 \
    --log-dir "outputs/marlmsr_seed${s}/logs" \
    --checkpoint-dir "outputs/marlmsr_seed${s}/checkpoints" || exit 1
done
