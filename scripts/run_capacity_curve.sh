#!/usr/bin/env bash
# ============================================================================
# CAPACITY-RESPONSE CURVE: one seed per width, SERIAL (single process owns the
# GPU). 5-way parallelism was 5x slower per process on this vGPU -- measured --
# so serial is strictly better here.
#
# WHY THIS CURVE DECIDES THE PAPER
#   Full-v3 (111,818 params) saturates at iter ~150 and then random-walks
#   (eval mean 3.009 @it150 -> 2.760 @it300). DTODRL v2 (1,383,193 params)
#   keeps improving to iter 270 (2.397). If cost falls monotonically with
#   width, the 2.748-vs-2.398 gap is a CAPACITY artefact and the iso-capacity
#   arm becomes the paper's headline comparison. If cost is flat in width,
#   capacity is NOT the cause and the attack has to move to the training
#   dynamics / PSC shaping instead.
#
#   3 points: 353K (h128,g2) -> 627K (h160,g3) -> 1,593K (h256,g3).
#   DTODRL v2 sits at 1,383K, i.e. between points 2 and 3.
#
# PROTOCOL: 300 iters x 16 rollouts, iter0300 checkpoint, 200 held-out
# episodes, test_seed 2000003, greedy -- identical to the frozen protocol.
# ============================================================================
set -u
cd /root/autodl-tmp/phase4-revised
PY=/root/autodl-tmp/HGA/bin/python
DRV=outputs/iso_capacity_driver.log
echo "===== CAPACITY CURVE START $(date '+%F %T') =====" >> "$DRV"

run_arm () {
  local TAG="$1" CFG="$2" ROOT="outputs/$1"
  mkdir -p "${ROOT}/logs" "${ROOT}/ckpt" "${ROOT}/eval"
  echo "[${TAG}] train start $(date '+%F %T')" >> "$DRV"
  ${PY} experiments/train_psc.py --config "${CFG}" \
    --algo gat_ppo --coordinator learned --seed 0 --iters 300 --device cuda \
    --log-dir "${ROOT}/logs" --checkpoint-dir "${ROOT}/ckpt" \
    > "${ROOT}/train.log" 2>&1
  local rc=$?
  echo "[${TAG}] train exit=${rc} $(date '+%F %T')" >> "$DRV"
  local CK="${ROOT}/ckpt/gat_ppo_learned_ia_psc_seed0/gat_ppo_learned_ia_psc_seed0_iter0300.pt"
  if [ ! -f "${CK}" ]; then echo "[${TAG}] MISSING checkpoint" >> "$DRV"; return 1; fi
  ${PY} experiments/evaluate_paper.py --method full --checkpoint "${CK}" \
    --episodes 200 --test-seed 2000003 --output-dir "${ROOT}/eval" \
    > "${ROOT}/eval.log" 2>&1
  echo "[${TAG}] eval exit=$? $(date '+%F %T')" >> "$DRV"
  ${PY} - <<PY
import json,glob
f=glob.glob('${ROOT}/eval/*summary.json')[0]
d=json.load(open(f))['summary']
print('[${TAG}] cost=%.4f ms=%.3f std=%.3f dvr=%.3f cloud=%.4f'%(
  d['weighted_cost']['mean'],d['makespan']['mean'],d['app_cost_std']['mean'],
  d['deadline_violation_ratio']['mean'],d['cloud_usage_ratio']['mean']))
PY
}

run_arm capA_h128 configs/conflict_stress_cost_full_v3_wide.yaml
run_arm capB_h160 configs/conflict_stress_cost_full_v3_wide160.yaml
run_arm capC_h256 configs/conflict_stress_cost_full_v3_wide256.yaml
echo "===== CAPACITY CURVE ALL DONE $(date '+%F %T') =====" >> "$DRV"
