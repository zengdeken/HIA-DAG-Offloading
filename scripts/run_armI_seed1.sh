#!/bin/bash
set -u
cd /root/autodl-tmp/phase4-revised
PY=/root/autodl-tmp/HGA/bin/python
CFG=configs/conflict_stress_cost_full_v3_dtodrl_sched.yaml
s=1
ROOT=outputs/armI_dtodrl_sched_seed1
mkdir -p "${ROOT}"
echo "[armI seed1] train start $(date +%T)"
$PY experiments/train_psc.py --config "${CFG}" \
  --algo gat_ppo --coordinator learned --seed 1 --iters 300 --device cuda \
  --pretrained-encoder outputs/armF_pt_h64_seed1/encoder.pt \
  --log-dir "${ROOT}/logs" --checkpoint-dir "${ROOT}/ckpt" \
  > "${ROOT}/train.log" 2>&1
echo "[armI seed1] train done $(date +%T)"
mkdir -p "${ROOT}/eval"
$PY experiments/evaluate_paper.py --method full \
  --checkpoint "${ROOT}/ckpt/gat_ppo_learned_ia_psc_seed1_pt/gat_ppo_learned_ia_psc_seed1_pt_iter0300.pt" \
  --episodes 200 --test-seed 2000003 --output-dir "${ROOT}/eval" \
  > "${ROOT}/eval.log" 2>&1
echo "[armI seed1] ALL DONE $(date +%T) $(grep weighted_cost ${ROOT}/eval.log|head -1)"
