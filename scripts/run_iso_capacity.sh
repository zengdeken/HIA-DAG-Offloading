#!/usr/bin/env bash
# ============================================================================
# ISO-CAPACITY CONTROL for the DTODRL v2 comparison.
#
# EVIDENCE THAT MOTIVATES THIS RUN
#   DTODRL v1 = 24,185 params -> cost 3.856
#   DTODRL v2 = 1,383,193 params -> cost 2.398
#   Same algorithm, same seeds, same budget: the ONLY change was width.
#   Full-v3   = 111,818 params -> cost 2.748
#   => the published comparison is a 12.4x capacity mismatch, not an iso-capacity
#      comparison, and the baseline's win tracks capacity, not method.
#
# ALSO: Full-v3 stops improving after iter ~150 (eval mean 3.009 at it150 ->
# 2.760 at it300, pure random walk in between), i.e. the 111K backbone saturates
# its representation early. DTODRL keeps improving to iter 270. That is a
# capacity/saturation signature, not a tuning signature.
#
# ARMS (only model width/depth differ):
#   wide      hidden=128 gat=2 ->   352,776 params (3.2x)
#   wide160   hidden=160 gat=3 ->   626,889 params (5.6x)
#   wide256   hidden=256 gat=3 -> 1,592,841 params (14.2x, >= DTODRL)
#
# PROTOCOL: identical to the Frozen protocol -- 300 iters x 16 rollouts,
# iter0300 checkpoint, 200 held-out episodes, test_seed 2000003, greedy.
# Usage: bash scripts/run_iso_capacity.sh <tag> <config>
# ============================================================================
set -u
TAG="${1:?tag}"
CFG="${2:?config}"
cd /root/autodl-tmp/phase4-revised
PY=/root/autodl-tmp/HGA/bin/python
ROOT="outputs/${TAG}"
mkdir -p "${ROOT}/logs" "${ROOT}/ckpt" "${ROOT}/eval"
echo "START ${TAG} $(date '+%F %T') cfg=${CFG}" > "${ROOT}/driver.log"

for s in 0 1 2 3 4; do
  ${PY} experiments/train_psc.py --config "${CFG}" \
    --algo gat_ppo --coordinator learned --seed "${s}" --iters 300 \
    --device cuda \
    --log-dir "${ROOT}/logs" --checkpoint-dir "${ROOT}/ckpt" \
    > "${ROOT}/train_seed${s}.log" 2>&1 &
  echo "  launched train seed${s} pid=$! $(date '+%T')" >> "${ROOT}/driver.log"
done
wait
echo "TRAIN_DONE $(date '+%F %T')" >> "${ROOT}/driver.log"

for s in 0 1 2 3 4; do
  CK="${ROOT}/ckpt/gat_ppo_learned_ia_psc_seed${s}/gat_ppo_learned_ia_psc_seed${s}_iter0300.pt"
  if [ ! -f "${CK}" ]; then echo "MISSING ckpt seed${s}" >> "${ROOT}/driver.log"; continue; fi
  ${PY} experiments/evaluate_paper.py --method full \
    --checkpoint "${CK}" --episodes 200 --test-seed 2000003 \
    --output-dir "${ROOT}/eval" > "${ROOT}/eval_seed${s}.log" 2>&1
  echo "  eval seed${s} done $(date '+%T')" >> "${ROOT}/driver.log"
done
echo "ALL_DONE $(date '+%F %T')" >> "${ROOT}/driver.log"
