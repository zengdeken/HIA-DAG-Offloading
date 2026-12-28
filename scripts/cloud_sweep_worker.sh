#!/bin/bash
# One worker = one (cell, method, seed) evaluation. Re-run safe via .ok markers.
ROOT=/root/autodl-tmp/phase4-revised
PY=/root/autodl-tmp/HGA/bin/python
OUT=outputs/cloud_sweep
LOG=$OUT/logs
CELL=$1   # e.g. p2_w1
METHOD=$2 # hia | dtodrl | rules
SEED=$3   # 0..4 or '-'
CFG=configs/cloud_sweep_${CELL}.yaml
TAG=${CELL}_${METHOD}${SEED:+_s$SEED}
[ "$METHOD" = rules ] && TAG=${CELL}_rules
mkdir -p $LOG
[ -e $LOG/$TAG.ok ] && { echo "[skip] $TAG"; exit 0; }
echo "[$(date +%H:%M:%S)] start $TAG" >> $LOG/worker.log
if [ "$METHOD" = hia ]; then
  CK=outputs/armT_score128x3_seed${SEED}/ckpt/gat_ppo_learned_ia_psc_seed${SEED}_pt/swa3_iter0300.pt
  DSH_COST_DUMP=$OUT/dumps/hia_${CELL}_s${SEED}.json   $PY experiments/evaluate_paper.py --method full --checkpoint $CK     --config $CFG --episodes 200 --test-seed 2000003 --device cpu     --output-dir $OUT/eval/hia_${CELL}_s${SEED} > $LOG/$TAG.log 2>&1
elif [ "$METHOD" = dtodrl ]; then
  CK=outputs/strong_baselines_v2/dtodrl/cost/seed${SEED}/checkpoints/dtodrl_seed${SEED}_iter0300.pt
  DSH_COST_DUMP=$OUT/dumps/dtodrl_${CELL}_s${SEED}.json   $PY experiments/eval_dtodrl_sweep.py --checkpoint $CK     --config $CFG --config-arch configs/conflict_stress_cost_stable.yaml     --episodes 200 --test-seed 2000003 --device cpu     --output-dir $OUT/eval/dtodrl_${CELL}_s${SEED} > $LOG/$TAG.log 2>&1
else
  $PY /root/autodl-tmp/overlay_rt/eval_rules_faithful.py --root $ROOT     --config $CFG --policy $SEED --episodes 200 --test-seed 2000003     --output-dir $OUT/eval/rule_${SEED}_${CELL} > $LOG/$TAG.log 2>&1
fi
rc=$?
echo "[$(date +%H:%M:%S)] done $TAG rc=$rc" >> $LOG/worker.log
[ $rc -eq 0 ] && touch $LOG/$TAG.ok
exit 0
