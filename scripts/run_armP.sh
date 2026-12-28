#!/bin/bash
# armP: same h64/2-layer model as armI, but
#   (a) 8x more PPO gradient steps per rollout batch (update_epochs 3->8,
#       minibatch 64->32), because approx_kl never exceeded 3.7e-3 against a
#       1e-2 target: the rollout data was never squeezed.
#   (b) one pinned training scenario stream shared by both seeds
#       (--env-seed 3000001) so seed variance is model variance only.
# The previously failing seed runs first: that is the decisive test.
set -u
cd /root/autodl-tmp/phase4-revised
PY=/root/autodl-tmp/HGA/bin/python
CFG=configs/conflict_stress_cost_full_v3_dtodrl_sched_grad.yaml
LOG=outputs/armP_queue.log
echo "[armP] start $(date +%T)" >> $LOG
for S in 1 0; do
  ROOT=outputs/armP_grad_envseed_seed${S}
  mkdir -p "${ROOT}"
  ENC=outputs/armF_pt_h64_seed${S}/encoder.pt
  if [ ! -f "${ENC}" ]; then
    $PY experiments/pretrain_encoder.py --config "${CFG}" --graphs 200 --epochs 50 \
       --lr 1e-3 --seed "${S}" --device cuda --out "${ENC}" > "${ROOT}/pretrain.log" 2>&1
  fi
  echo "[armP s$S] train start $(date +%T)" >> $LOG
  $PY experiments/train_psc.py --config "${CFG}" --algo gat_ppo --coordinator learned \
     --seed "${S}" --env-seed 3000001 --iters 300 --device cuda \
     --pretrained-encoder "${ENC}" \
     --log-dir "${ROOT}/logs" --checkpoint-dir "${ROOT}/ckpt" \
     > "${ROOT}/train.log" 2>&1 || echo "[armP s$S] TRAIN FAILED" >> $LOG
  echo "[armP s$S] train done $(date +%T)" >> $LOG
  CK="${ROOT}/ckpt/gat_ppo_learned_ia_psc_seed${S}_pt/gat_ppo_learned_ia_psc_seed${S}_pt_iter0300.pt"
  $PY experiments/evaluate_paper.py --method full --checkpoint "${CK}" \
     --episodes 200 --test-seed 2000003 --output-dir "${ROOT}/eval" > "${ROOT}/eval.log" 2>&1
  echo "[armP s$S] RAW $(date +%T) $(grep -o 'weighted_cost[^,}]*' ${ROOT}/eval.log | head -1)" >> $LOG
  SWA="${ROOT}/ckpt_swa/gat_ppo_learned_ia_psc_seed${S}_pt/gat_ppo_learned_ia_psc_seed${S}_pt_iter0300.pt"
  $PY experiments/avg_ckpt.py --ckpt-dir "$(dirname "${CK}")" --last 3 --out "${SWA}" > "${ROOT}/swa.log" 2>&1
  $PY experiments/evaluate_paper.py --method full --checkpoint "${SWA}" \
     --episodes 200 --test-seed 2000003 --output-dir "${ROOT}/eval_swa" > "${ROOT}/eval_swa.log" 2>&1
  echo "[armP s$S] SWA3 $(date +%T) $(grep -o 'weighted_cost[^,}]*' ${ROOT}/eval_swa.log | head -1)" >> $LOG
done
echo "[armP] DONE $(date +%T)" >> $LOG
