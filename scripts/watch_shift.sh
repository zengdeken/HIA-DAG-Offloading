#!/bin/bash
# Wait for the in-flight armL seed0 run to finish, then take over the queue:
# stop the old wrappers so armM (h224/3L, too slow for tonight) cannot start,
# and run armL seed1 -- the decisive variance test -- serially instead.
set -u
cd /root/autodl-tmp/phase4-revised
PY=/root/autodl-tmp/HGA/bin/python
CFG=configs/conflict_stress_cost_full_v3_dtodrl_sched_h128l3.yaml
LOG=outputs/shift_queue.log

echo "[shift] armed $(date +%T)" >> $LOG
# wait for the running seed0 trainer to exit (do NOT touch it while alive)
while pgrep -f "armL_h128l3_seed0/ckpt" > /dev/null; do sleep 20; done
echo "[shift] seed0 trainer gone $(date +%T)" >> $LOG
sleep 5
kill 23438 26506 26606 2>/dev/null
pkill -9 -f "armM_h224l3" 2>/dev/null
sleep 5
pgrep -af "train_psc.py" >> $LOG 2>&1
echo "[shift] leftovers cleared $(date +%T)" >> $LOG

S=1
ROOT=outputs/armL_h128l3_seed${S}
mkdir -p "${ROOT}"
echo "[shift] seed1 pretrain $(date +%T)" >> $LOG
$PY experiments/pretrain_encoder.py --config "${CFG}" --graphs 200 --epochs 50 \
   --lr 1e-3 --seed "${S}" --device cuda --out "${ROOT}/encoder.pt" \
   > "${ROOT}/pretrain.log" 2>&1 || { echo "[shift] PRETRAIN FAILED" >> $LOG; tail -5 "${ROOT}/pretrain.log" >> $LOG; }
echo "[shift] seed1 train start $(date +%T)" >> $LOG
$PY experiments/train_psc.py --config "${CFG}" --algo gat_ppo --coordinator learned \
   --seed "${S}" --iters 300 --device cuda --pretrained-encoder "${ROOT}/encoder.pt" \
   --log-dir "${ROOT}/logs" --checkpoint-dir "${ROOT}/ckpt" \
   > "${ROOT}/train.log" 2>&1 || { echo "[shift] TRAIN FAILED" >> $LOG; tail -5 "${ROOT}/train.log" >> $LOG; }
echo "[shift] seed1 train done $(date +%T)" >> $LOG
CK="${ROOT}/ckpt/gat_ppo_learned_ia_psc_seed${S}_pt/gat_ppo_learned_ia_psc_seed${S}_pt_iter0300.pt"
echo "[shift] seed1 eval start $(date +%T)" >> $LOG
$PY experiments/evaluate_paper.py --method full --checkpoint "${CK}" \
   --episodes 200 --test-seed 2000003 --output-dir "${ROOT}/eval" > "${ROOT}/eval.log" 2>&1
echo "[shift] seed1 RAW $(date +%T) $(grep -o 'weighted_cost[^,}]*' ${ROOT}/eval.log | head -1)" >> $LOG
SWA="${ROOT}/ckpt_swa/gat_ppo_learned_ia_psc_seed${S}_pt/gat_ppo_learned_ia_psc_seed${S}_pt_iter0300.pt"
$PY experiments/avg_ckpt.py --ckpt-dir "$(dirname "${CK}")" --last 3 --out "${SWA}" > "${ROOT}/swa.log" 2>&1
$PY experiments/evaluate_paper.py --method full --checkpoint "${SWA}" \
   --episodes 200 --test-seed 2000003 --output-dir "${ROOT}/eval_swa" > "${ROOT}/eval_swa.log" 2>&1
echo "[shift] seed1 SWA3 $(date +%T) $(grep -o 'weighted_cost[^,}]*' ${ROOT}/eval_swa.log | head -1)" >> $LOG
echo "[shift] DONE $(date +%T)" >> $LOG
