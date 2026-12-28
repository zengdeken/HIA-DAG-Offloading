#!/bin/bash
# Waits for run_armL.sh (armL s0 -> armM s0) to finish, then runs seed 1 of the
# same two arms.  Serialised on purpose: two concurrent trainings are ~2x slower
# each, so concurrency buys nothing and risks the iter0 stall seen before.
set -u
cd /root/autodl-tmp/phase4-revised
PY=/root/autodl-tmp/HGA/bin/python

while pgrep -f "scripts/run_armL.sh" > /dev/null; do sleep 120; done
echo "[armL2] queue head free, start $(date +%T)"

run_one() {
  local TAG=$1; local CFG=$2; local S=$3
  local ROOT=outputs/${TAG}_seed${S}
  mkdir -p "${ROOT}"
  echo "[$TAG seed$S] pretrain $(date +%T)"
  $PY experiments/pretrain_encoder.py --config "${CFG}" --graphs 200 --epochs 50 \
     --lr 1e-3 --seed "${S}" --device cuda --out "${ROOT}/encoder.pt" \
     > "${ROOT}/pretrain.log" 2>&1 || { echo "[$TAG seed$S] PRETRAIN FAILED"; tail -5 "${ROOT}/pretrain.log"; return 1; }
  echo "[$TAG seed$S] train start $(date +%T)"
  $PY experiments/train_psc.py --config "${CFG}" --algo gat_ppo --coordinator learned \
     --seed "${S}" --iters 300 --device cuda --pretrained-encoder "${ROOT}/encoder.pt" \
     --log-dir "${ROOT}/logs" --checkpoint-dir "${ROOT}/ckpt" \
     > "${ROOT}/train.log" 2>&1 || { echo "[$TAG seed$S] TRAIN FAILED"; tail -5 "${ROOT}/train.log"; return 1; }
  local CK="${ROOT}/ckpt/gat_ppo_learned_ia_psc_seed${S}_pt/gat_ppo_learned_ia_psc_seed${S}_pt_iter0300.pt"
  echo "[$TAG seed$S] eval start $(date +%T)"
  $PY experiments/evaluate_paper.py --method full --checkpoint "${CK}" \
     --episodes 200 --test-seed 2000003 --output-dir "${ROOT}/eval" \
     > "${ROOT}/eval.log" 2>&1
  echo "[$TAG seed$S] DONE $(date +%T) $(grep -o 'weighted_cost[^,}]*' ${ROOT}/eval.log | head -1)"
}
run_one armL_h128l3 configs/conflict_stress_cost_full_v3_dtodrl_sched_h128l3.yaml 1
run_one armM_h224l3 configs/conflict_stress_cost_full_v3_dtodrl_sched_h224l3.yaml 1
echo "[armL2] ALL DONE $(date +%T)"
