#!/bin/bash
# armF multi-seed sweep, v2.
# Phase 1: serial pre-training (each takes ~70s on CPU; running two at once
#          deadlocks, cause not yet found -> keep it strictly serial).
# Phase 2: 2-way parallel training + 200ep evaluation.
set -u
cd /root/autodl-tmp/phase4-revised
PY=/root/autodl-tmp/HGA/bin/python
CFG=configs/conflict_stress_cost_full_v3.yaml
MAXJOBS=2

for s in 1 2 3 4; do
  ROOT=outputs/armF_pt_h64_seed${s}
  mkdir -p "${ROOT}"
  echo "[seed $s] pretrain start $(date +%T)"
  $PY experiments/pretrain_encoder.py --config "${CFG}" --seed "${s}" \
    --graphs 200 --epochs 50 --device cpu --out "${ROOT}/encoder.pt" \
    > "${ROOT}/pretrain.log" 2>&1
  echo "[seed $s] pretrain done $(date +%T) $(tail -1 ${ROOT}/pretrain.log)"
done

run_train_eval() {
  local s=$1
  local ROOT=outputs/armF_pt_h64_seed${s}
  echo "[seed $s] train start $(date +%T)"
  $PY experiments/train_psc.py --config "${CFG}" \
    --algo gat_ppo --coordinator learned --seed "${s}" --iters 300 --device cuda \
    --pretrained-encoder "${ROOT}/encoder.pt" \
    --log-dir "${ROOT}/logs" --checkpoint-dir "${ROOT}/ckpt" \
    > "${ROOT}/train.log" 2>&1
  echo "[seed $s] train done $(date +%T)"
  mkdir -p "${ROOT}/eval"
  $PY experiments/evaluate_paper.py --method full \
    --checkpoint "${ROOT}/ckpt/gat_ppo_learned_ia_psc_seed${s}_pt/gat_ppo_learned_ia_psc_seed${s}_pt_iter0300.pt" \
    --episodes 200 --test-seed 2000003 --output-dir "${ROOT}/eval" \
    > "${ROOT}/eval.log" 2>&1
  echo "[seed $s] ALL DONE $(date +%T)"
}

for s in 1 2 3 4; do
  while [ "$(jobs -rp | wc -l)" -ge "$MAXJOBS" ]; do sleep 20; done
  run_train_eval "$s" &
  sleep 3
done
wait
echo "[sweep] ALL SEEDS DONE $(date +%T)"
