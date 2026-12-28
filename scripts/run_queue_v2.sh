#!/usr/bin/env bash
# ============================================================================
# QUEUE v2.  Waits for the already-running capA training (pid 2977) to exit,
# then (a) runs the frozen 200-episode evaluation on capA, (b) trains and
# evaluates arm D = Full-v3 architecture (hidden 64) with the annealing horizon
# repaired (anneal_iters 64 -> 240).
#
# WHY arm D:  conflict_stress_cost_stable.yaml carries
#   rl.ppo.anneal_iters: 64   # "old 80-iteration run ... endpoint at ~iter 64"
# so actor LR hits 2e-5 and entropy hits 0.002 by iter 75, and 79% of a
# 300-iteration budget runs at ~1/15 of DTODRL's constant lr=3e-4.
# arm D isolates that single cause at unchanged capacity.
# ============================================================================
set -u
cd /root/autodl-tmp/phase4-revised
PY=/root/autodl-tmp/HGA/bin/python
DRV=outputs/queue_driver.log
echo "===== QUEUE v2 START $(date '+%F %T') =====" >> "$DRV"

echo "[queue] waiting for capA pid 2977 $(date '+%F %T')" >> "$DRV"
while kill -0 2977 2>/dev/null; do sleep 20; done
echo "[queue] capA training exited $(date '+%F %T')" >> "$DRV"

eval_arm () {
  local TAG="$1" ROOT="$2" CK=""
  for d in ckpt checkpoints; do
    CK=$(ls -1 "${ROOT}/${d}"/*/*iter0300.pt 2>/dev/null | head -1)
    [ -n "$CK" ] && break
  done
  if [ -z "$CK" ]; then echo "[${TAG}] MISSING iter0300" >> "$DRV"; return 1; fi
  echo "[${TAG}] eval on ${CK}" >> "$DRV"
  mkdir -p "${ROOT}/eval"
  ${PY} experiments/evaluate_paper.py --method full --checkpoint "$CK" \
    --episodes 200 --test-seed 2000003 --output-dir "${ROOT}/eval" \
    > "${ROOT}/eval.log" 2>&1
  echo "[${TAG}] eval exit=$? $(date '+%F %T')" >> "$DRV"
  ${PY} - <<PY
import json,glob
f=glob.glob('${ROOT}/eval/*summary.json')[0]
d=json.load(open(f))['summary']
print('[${TAG}] cost=%.4f ms=%.3f std=%.3f dvr=%.4f cloud=%.4f'
      % (d['weighted_cost']['mean'],d['makespan']['mean'],d['app_cost_std']['mean'],
         d['deadline_violation_ratio']['mean'],d['cloud_usage_ratio']['mean']))
PY
}

train_arm () {
  local TAG="$1" CFG="$2" ROOT="outputs/$1"
  mkdir -p "${ROOT}/logs" "${ROOT}/ckpt"
  echo "[${TAG}] train start $(date '+%F %T')" >> "$DRV"
  ${PY} experiments/train_psc.py --config "${CFG}" \
    --algo gat_ppo --coordinator learned --seed 0 --iters 300 --device cuda \
    --log-dir "${ROOT}/logs" --checkpoint-dir "${ROOT}/ckpt" \
    > "${ROOT}/train.log" 2>&1
  echo "[${TAG}] train exit=$? $(date '+%F %T')" >> "$DRV"
}

eval_arm capA_h128 outputs/capA_h128
train_arm armD_anneal_h64 configs/conflict_stress_cost_full_v3_anneal.yaml
eval_arm armD_anneal_h64 outputs/armD_anneal_h64
echo "===== QUEUE v2 DONE $(date '+%F %T') =====" >> "$DRV"
