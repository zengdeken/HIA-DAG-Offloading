#!/bin/bash
cd /root/autodl-tmp/phase4-revised
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=/root/autodl-tmp/HGA/bin/python
L=outputs/dumps/scale.log
CK0=outputs/armP_grad_envseed_seed0/ckpt/gat_ppo_learned_ia_psc_seed0_pt/swa3_iter0300.pt
CK1=outputs/armP_grad_envseed_seed1/ckpt/gat_ppo_learned_ia_psc_seed1_pt/swa3_iter0300.pt
DT=outputs/strong_baselines_v2/dtodrl/cost/seed0/checkpoints/dtodrl_seed0_iter0300.pt
for N in 10 20 40; do
  CFG=configs/scaleapp${N}.yaml
  DSH_COST_DUMP=outputs/dumps/scaleapp${N}_ours_s0.json $PY experiments/evaluate_paper.py --method full \
    --checkpoint $CK0 --config $CFG --episodes 100 --test-seed 2000003 \
    --output-dir outputs/dumps/scaleapp${N}_ours_s0 >> $L 2>&1
  echo "[$(date +%H:%M:%S)] scaleapp${N} ours_s0 done" >> $L
  DSH_COST_DUMP=outputs/dumps/scaleapp${N}_ours_s1.json $PY experiments/evaluate_paper.py --method full \
    --checkpoint $CK1 --config $CFG --episodes 100 --test-seed 2000003 \
    --output-dir outputs/dumps/scaleapp${N}_ours_s1 >> $L 2>&1
  echo "[$(date +%H:%M:%S)] scaleapp${N} ours_s1 done" >> $L
  DSH_COST_DUMP=outputs/dumps/scaleapp${N}_dtodrl_s0.json $PY experiments/eval_dtodrl.py \
    --checkpoint $DT --config $CFG --episodes 100 --test-seed 2000003 \
    --output-dir outputs/dumps/scaleapp${N}_dtodrl_s0 >> $L 2>&1
  echo "[$(date +%H:%M:%S)] scaleapp${N} dtodrl_s0 done" >> $L
done
echo "[$(date +%H:%M:%S)] SCALE ALL DONE" >> $L