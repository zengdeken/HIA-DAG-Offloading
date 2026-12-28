#!/bin/bash
set -u
cd /root/autodl-tmp/phase4-revised
PY=/root/autodl-tmp/HGA/bin/python
CFG=configs/conflict_stress_cost_full_v3_j.yaml
run_one() {
  local s=$1; local ENC=$2
  local ROOT=outputs/armJ_lrconst_entdecay_seed${s}
  mkdir -p "${ROOT}"
  echo "[seed $s] train start $(date +%T)"
  $PY experiments/train_psc.py --config "${CFG}" \
    --algo gat_ppo --coordinator learned --seed "${s}" --iters 300 --device cuda \
    --pretrained-encoder "${ENC}" \
    --log-dir "${ROOT}/logs" --checkpoint-dir "${ROOT}/ckpt" > "${ROOT}/train.log" 2>&1
  echo "[seed $s] train done $(date +%T)"
  mkdir -p "${ROOT}/eval"
  $PY experiments/evaluate_paper.py --method full \
    --checkpoint "${ROOT}/ckpt/gat_ppo_learned_ia_psc_seed${s}_pt/gat_ppo_learned_ia_psc_seed${s}_pt_iter0300.pt" \
    --episodes 200 --test-seed 2000003 --output-dir "${ROOT}/eval" > "${ROOT}/eval.log" 2>&1
  echo "[seed $s] ALL DONE $(date +%T) $(grep weighted_cost ${ROOT}/eval.log|head -1)"
}
run_one 0 outputs/pretrain_encoder/encoder_h64.pt &
sleep 5
run_one 1 outputs/armF_pt_h64_seed1/encoder.pt &
wait
echo "[armJ] ALL DONE $(date +%T)"
