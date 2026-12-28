#!/bin/bash
# Third slot: armL seed2 right after the seed1 run, then the trajectory probes.
set -u
cd /root/autodl-tmp/phase4-revised
PY=/root/autodl-tmp/HGA/bin/python
CFG=configs/conflict_stress_cost_full_v3_dtodrl_sched_h128l3.yaml
LOG=outputs/seed2_queue.log
echo "[s2] armed $(date +%T)" >> $LOG
while pgrep -f "scripts/watch_shift.sh" > /dev/null; do sleep 30; done
echo "[s2] shift free, start $(date +%T)" >> $LOG
S=2
ROOT=outputs/armL_h128l3_seed${S}
mkdir -p "${ROOT}"
$PY experiments/pretrain_encoder.py --config "${CFG}" --graphs 200 --epochs 50 \
   --lr 1e-3 --seed "${S}" --device cuda --out "${ROOT}/encoder.pt" \
   > "${ROOT}/pretrain.log" 2>&1 || echo "[s2] PRETRAIN FAILED" >> $LOG
echo "[s2] train start $(date +%T)" >> $LOG
$PY experiments/train_psc.py --config "${CFG}" --algo gat_ppo --coordinator learned \
   --seed "${S}" --iters 300 --device cuda --pretrained-encoder "${ROOT}/encoder.pt" \
   --log-dir "${ROOT}/logs" --checkpoint-dir "${ROOT}/ckpt" \
   > "${ROOT}/train.log" 2>&1 || echo "[s2] TRAIN FAILED" >> $LOG
echo "[s2] train done $(date +%T)" >> $LOG
CK="${ROOT}/ckpt/gat_ppo_learned_ia_psc_seed${S}_pt/gat_ppo_learned_ia_psc_seed${S}_pt_iter0300.pt"
$PY experiments/evaluate_paper.py --method full --checkpoint "${CK}" \
   --episodes 200 --test-seed 2000003 --output-dir "${ROOT}/eval" > "${ROOT}/eval.log" 2>&1
echo "[s2] RAW $(date +%T) $(grep -o 'weighted_cost[^,}]*' ${ROOT}/eval.log | head -1)" >> $LOG
SWA="${ROOT}/ckpt_swa/gat_ppo_learned_ia_psc_seed${S}_pt/gat_ppo_learned_ia_psc_seed${S}_pt_iter0300.pt"
$PY experiments/avg_ckpt.py --ckpt-dir "$(dirname "${CK}")" --last 3 --out "${SWA}" > "${ROOT}/swa.log" 2>&1
$PY experiments/evaluate_paper.py --method full --checkpoint "${SWA}" \
   --episodes 200 --test-seed 2000003 --output-dir "${ROOT}/eval_swa" > "${ROOT}/eval_swa.log" 2>&1
echo "[s2] SWA3 $(date +%T) $(grep -o 'weighted_cost[^,}]*' ${ROOT}/eval_swa.log | head -1)" >> $LOG
for Sx in 0 1 2; do
  D=outputs/armL_h128l3_seed${Sx}/ckpt/gat_ppo_learned_ia_psc_seed${Sx}_pt
  [ -d "$D" ] || continue
  for IT in 200 250 300; do
    CKX=$(ls ${D}/*iter0${IT}.pt 2>/dev/null | head -1)
    [ -n "$CKX" ] || continue
    $PY -u experiments/diag_order.py --checkpoint "$CKX" --episodes 100 \
        --variants default --output outputs/traj_armL_s${Sx}_it${IT}.json >> $LOG 2>&1
    echo "[s2] traj s$Sx it$IT $(date +%T)" >> $LOG
  done
done
$PY scripts/collect_results.py > outputs/RESULTS_NOW.md 2>&1
echo "[s2] ALL DONE $(date +%T)" >> $LOG
