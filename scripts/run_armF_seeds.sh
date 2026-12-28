#!/bin/bash
# armF multi-seed sweep: Full-v3 + per-seed unsupervised encoder pre-training.
# Each seed gets its OWN encoder trained on its OWN 200 graphs (the pre-training
# step takes seconds, so there is no reason to share it across seeds).
set -u
cd /root/autodl-tmp/phase4-revised
PY=/root/autodl-tmp/HGA/bin/python
CFG=configs/conflict_stress_cost_full_v3.yaml
MAXJOBS=2
G_PID=${1:-0}

run_one() {
  local s=$1
  local ROOT=outputs/armF_pt_h64_seed${s}
  mkdir -p "${ROOT}"
  echo "[seed $s] pretrain start $(date +%T)"
  $PY experiments/pretrain_encoder.py --config "${CFG}" --seed "${s}" \
    --graphs 200 --epochs 50 --out "${ROOT}/encoder.pt" \
    > "${ROOT}/pretrain.log" 2>&1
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
  if [ "$s" = "2" ] && [ "$G_PID" != "0" ]; then
    while kill -0 "$G_PID" 2>/dev/null; do sleep 20; done
  fi
  run_one "$s" &
  sleep 3
done
wait
echo "[sweep] ALL SEEDS DONE $(date +%T)"
