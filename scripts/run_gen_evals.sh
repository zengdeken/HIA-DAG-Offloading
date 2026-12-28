#!/usr/bin/env bash
# Generalization frozen evals: 4 learned methods + HEFT across 3 dimensions.
set -u
cd /root/autodl-tmp/phase4-revised
PY=/root/autodl-tmp/HGA/bin/python
TS=2000003
EP=200
OUT=outputs/paper_eval_gen
LOG=$OUT/runner.log
mkdir -p $OUT

run_gat () {   # $1 config, $2 outdir
  for s in 0 1 2 3 4; do
    $PY experiments/evaluate_paper.py --method gat \
      --checkpoint outputs/checkpoints/gat_ppo_seed${s}/gat_ppo_seed${s}_iter0300.pt \
      --config $1 --episodes $EP --test-seed $TS --output-dir $2 \
      >> $LOG 2>&1 || echo "FAIL gat $1 seed$s" >> $LOG
  done
}
run_full () {
  for s in 0 1 2 3 4; do
    $PY experiments/evaluate_paper.py --method full \
      --checkpoint outputs/full_v3_fixed_seed${s}/checkpoints/gat_ppo_learned_ia_psc_seed${s}/gat_ppo_learned_ia_psc_seed${s}_iter0300.pt \
      --config $1 --episodes $EP --test-seed $TS --output-dir $2 \
      >> $LOG 2>&1 || echo "FAIL full $1 seed$s" >> $LOG
  done
}
run_mappo () {
  for s in 0 1 2 3 4; do
    $PY experiments/evaluate_flat_paper.py --algo mappo \
      --checkpoint outputs/checkpoints/mappo_formal/mappo/seed${s}/mappo_seed${s}_iter0300.pt \
      --config $1 --episodes $EP --test-seed $TS --output-dir $2 \
      >> $LOG 2>&1 || echo "FAIL mappo $1 seed$s" >> $LOG
  done
}
run_s2s () {
  for s in 0 1 2 3 4; do
    $PY experiments/evaluate_strong_baseline.py --baseline s2s_drl \
      --checkpoint outputs/strong_baselines_v1/s2s_drl/formal300/checkpoints/s2s_drl_seed${s}/s2s_drl_seed${s}_iter0300.pt \
      --config $1 --episodes $EP --test-seed $TS --output-dir $2 \
      >> $LOG 2>&1 || echo "FAIL s2s $1 seed$s" >> $LOG
  done
}
run_heft () {
  $PY experiments/evaluate_rule_paper.py --config $1 --episodes $EP \
    --test-seed $TS --output-dir $2 >> $LOG 2>&1 \
    || echo "FAIL heft $1" >> $LOG
}

for cfg in gen_topo_fft gen_topo_gauss gen_topo_montage gen_topo_epigenomics gen_topo_chain gen_scale200 gen_scale300; do
  echo "===== $cfg $(date +%H:%M:%S) =====" >> $LOG
  run_gat  configs/$cfg.yaml $OUT/$cfg/gat
  run_full configs/$cfg.yaml $OUT/$cfg/full
  run_mappo configs/$cfg.yaml $OUT/$cfg/mappo
  run_s2s  configs/$cfg.yaml $OUT/$cfg/s2s
  run_heft configs/$cfg.yaml $OUT/$cfg
done

# dim 3: server count — only pointer-head methods + HEFT apply
for cfg in gen_srv5 gen_srv8; do
  echo "===== $cfg $(date +%H:%M:%S) =====" >> $LOG
  run_gat  configs/$cfg.yaml $OUT/$cfg/gat
  run_full configs/$cfg.yaml $OUT/$cfg/full
  run_heft configs/$cfg.yaml $OUT/$cfg
done
echo "ALL GEN EVALS DONE $(date +%H:%M:%S)" >> $LOG
