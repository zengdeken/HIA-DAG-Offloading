#!/bin/bash
# Wait for armF (pid 6596) -> evaluate armF -> train Full-v5-ORD -> evaluate it.
set -u
cd /root/autodl-tmp/phase4-revised
PY=/root/autodl-tmp/HGA/bin/python

while kill -0 6596 2>/dev/null; do sleep 20; done
echo "[queue] armF finished at $(date +%T)"

mkdir -p outputs/armF_pt_h64/eval
$PY experiments/evaluate_paper.py --method full \
  --checkpoint outputs/armF_pt_h64/ckpt/gat_ppo_learned_ia_psc_seed0_pt/gat_ppo_learned_ia_psc_seed0_pt_iter0300.pt \
  --episodes 200 --test-seed 2000003 --output-dir outputs/armF_pt_h64/eval \
  > outputs/armF_pt_h64/eval.log 2>&1
echo "[queue] armF eval done at $(date +%T)"

mkdir -p outputs/armG_order_h64
$PY experiments/train_psc.py --config configs/conflict_stress_cost_full_v3_order.yaml \
  --algo gat_ppo --coordinator learned --seed 0 --iters 300 --device cuda \
  --log-dir outputs/armG_order_h64/logs \
  --checkpoint-dir outputs/armG_order_h64/ckpt \
  > outputs/armG_order_h64/train.log 2>&1
echo "[queue] armG train done at $(date +%T)"

mkdir -p outputs/armG_order_h64/eval
$PY experiments/evaluate_paper.py --method full \
  --checkpoint outputs/armG_order_h64/ckpt/gat_ppo_learned_ia_psc_seed0/gat_ppo_learned_ia_psc_seed0_iter0300.pt \
  --episodes 200 --test-seed 2000003 --output-dir outputs/armG_order_h64/eval \
  > outputs/armG_order_h64/eval.log 2>&1
echo "[queue] ALL DONE at $(date +%T)"
