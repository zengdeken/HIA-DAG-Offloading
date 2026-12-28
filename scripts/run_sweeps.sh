#!/usr/bin/env bash
# Parameter-sweep frozen evals (4 methods) then Gantt/bench dump, then lambda queue.
set -u
cd /root/autodl-tmp/phase4-revised
PY=/root/autodl-tmp/HGA/bin/python
TS=2000003
OUT=outputs/paper_eval_sweep
LOG=$OUT/runner.log
mkdir -p $OUT

run4 () {  # $1 = config name (no .yaml)
  for s in 0 1 2 3 4; do
    $PY experiments/evaluate_paper.py --method gat \
      --checkpoint outputs/checkpoints/gat_ppo_seed${s}/gat_ppo_seed${s}_iter0300.pt \
      --config configs/$1.yaml --episodes 200 --test-seed $TS --output-dir $OUT/$1/gat >> $LOG 2>&1
  done
  for s in 0 1 2 3 4; do
    $PY experiments/evaluate_paper.py --method full \
      --checkpoint outputs/full_v3_fixed_seed${s}/checkpoints/gat_ppo_learned_ia_psc_seed${s}/gat_ppo_learned_ia_psc_seed${s}_iter0300.pt \
      --config configs/$1.yaml --episodes 200 --test-seed $TS --output-dir $OUT/$1/full >> $LOG 2>&1
  done
  for s in 0 1 2 3 4; do
    $PY experiments/evaluate_strong_baseline.py --baseline s2s_drl \
      --checkpoint outputs/strong_baselines_v1/s2s_drl/formal300/checkpoints/s2s_drl_seed${s}/s2s_drl_seed${s}_iter0300.pt \
      --config configs/$1.yaml --episodes 200 --test-seed $TS --output-dir $OUT/$1/s2s >> $LOG 2>&1
  done
  $PY experiments/evaluate_rule_paper.py --config configs/$1.yaml --episodes 200 \
    --test-seed $TS --output-dir $OUT/$1 >> $LOG 2>&1
  echo "done $1 $(date +%H:%M:%S)" >> $LOG
}

for cfg in sw_bw05 sw_bw20 sw_q2 sw_q4 sw_dl_tight sw_dl_loose; do
  echo "===== $cfg =====" >> $LOG
  run4 $cfg
done
echo "SWEEP DONE" >> $LOG

# gantt + inference benchmark
$PY - < /tmp/dump_gantt_bench.py >> $LOG 2>&1 && echo "GANTT DONE" >> $LOG

# lambda sensitivity training: 3 seeds each for 0.10 / 0.25 / 1.00 (sequential, overnight)
for lam in psc01 psc025 psc100; do
  for s in 0 1 2; do
    $PY experiments/train_psc.py --config configs/conflict_stress_cost_${lam}.yaml \
      --algo gat_ppo --coordinator learned --seed $s --iters 300 \
      --log-dir outputs/lambda_${lam}_seed${s}/logs \
      --checkpoint-dir outputs/lambda_${lam}_seed${s}/checkpoints >> $LOG 2>&1 || exit 1
    echo "lambda ${lam} seed${s} done $(date +%H:%M:%S)" >> $LOG
  done
done
echo "ALL DONE $(date +%H:%M:%S)" >> $LOG
