#!/bin/bash
# Morning queue: finish the 5-seed table for armP (grad 8x + pinned scenario
# stream + SWA3). Seeds 0 and 1 are already done (2.3860 / 2.4849 after SWA3);
# this adds seeds 2, 3, 4 so the mean/SD is comparable to DTODRL's 5-seed line.
set -u
cd /root/autodl-tmp/phase4-revised
PY=/root/autodl-tmp/HGA/bin/python
CFG=configs/conflict_stress_cost_full_v3_dtodrl_sched_grad.yaml
LOG=outputs/armP_queue.log
echo "[tomorrow] start $(date +%T)" >> $LOG
for S in 2 3 4; do
  ROOT=outputs/armP_grad_envseed_seed${S}
  mkdir -p "${ROOT}"
  ENC=outputs/armF_pt_h64_seed${S}/encoder.pt
  [ -f "${ENC}" ] || $PY experiments/pretrain_encoder.py --config "${CFG}" --graphs 200 \
      --epochs 50 --lr 1e-3 --seed "${S}" --device cuda --out "${ENC}" > "${ROOT}/pretrain.log" 2>&1
  echo "[tomorrow s$S] train start $(date +%T)" >> $LOG
  $PY experiments/train_psc.py --config "${CFG}" --algo gat_ppo --coordinator learned \
     --seed "${S}" --env-seed 3000001 --iters 300 --device cuda \
     --pretrained-encoder "${ENC}" --log-dir "${ROOT}/logs" --checkpoint-dir "${ROOT}/ckpt" \
     > "${ROOT}/train.log" 2>&1 || echo "[tomorrow s$S] TRAIN FAILED" >> $LOG
  D="${ROOT}/ckpt/gat_ppo_learned_ia_psc_seed${S}_pt"
  CK="${D}/gat_ppo_learned_ia_psc_seed${S}_pt_iter0300.pt"
  $PY experiments/evaluate_paper.py --method full --checkpoint "${CK}" --episodes 200 \
     --test-seed 2000003 --output-dir "${ROOT}/eval" > "${ROOT}/eval.log" 2>&1
  echo "[tomorrow s$S] RAW $(date +%T) $(grep -o 'weighted_cost[^,}]*' ${ROOT}/eval.log | head -1)" >> $LOG
  SWA="${ROOT}/ckpt_swa/gat_ppo_learned_ia_psc_seed${S}_pt/gat_ppo_learned_ia_psc_seed${S}_pt_iter0300.pt"
  $PY experiments/avg_ckpt.py --ckpt-dir "${D}" --last 3 --out "${SWA}" > "${ROOT}/swa.log" 2>&1
  $PY experiments/evaluate_paper.py --method full --checkpoint "${SWA}" --episodes 200 \
     --test-seed 2000003 --output-dir "${ROOT}/eval_swa" > "${ROOT}/eval_swa.log" 2>&1
  echo "[tomorrow s$S] SWA3 $(date +%T) $(grep -o 'weighted_cost[^,}]*' ${ROOT}/eval_swa.log | head -1)" >> $LOG
done
$PY scripts/collect_results.py > outputs/RESULTS_NOW.md 2>&1
echo "[tomorrow] DONE $(date +%T)" >> $LOG
