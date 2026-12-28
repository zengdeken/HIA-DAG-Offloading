#!/bin/bash
cd /root/autodl-tmp/phase4-revised
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 NUMEXPR_NUM_THREADS=6
PY=/root/autodl-tmp/HGA/bin/python
CFG=configs/conflict_stress_cost_full_v3_dtodrl_sched_grad.yaml
LOG=outputs/today.log
say(){ echo "[$(date +%H:%M:%S)] $*" >> $LOG; }
mkdir -p outputs/dumps
say "=== parallel 3 seeds (OMP=6, -u) ==="
for S in 2 3 4; do
  ROOT=outputs/armP_grad_envseed_seed${S}
  ENC=outputs/armF_pt_h64_seed${S}/encoder.pt
  G=$(( S % 2 ))
  CUDA_VISIBLE_DEVICES=$G $PY -u experiments/train_psc.py --config $CFG --algo gat_ppo --coordinator learned \
    --seed $S --env-seed 3000001 --iters 300 --device cuda --pretrained-encoder $ENC \
    --log-dir $ROOT/logs --checkpoint-dir $ROOT/ckpt > $ROOT/train.log 2>&1 &
  say "seed${S} launched pid=$! gpu=$G"
done
wait
say "all 3 trainings finished"
for S in 2 3 4; do
  ROOT=outputs/armP_grad_envseed_seed${S}
  D=$ROOT/ckpt/gat_ppo_learned_ia_psc_seed${S}_pt
  $PY experiments/avg_ckpt.py --ckpt-dir $D --pattern "*_iter*.pt" --last 3 --out $D/swa3_iter0300.pt >> $LOG 2>&1
  DSH_COST_DUMP=outputs/dumps/armP_s${S}_iter0300.json $PY experiments/evaluate_paper.py --method full \
    --checkpoint $D/gat_ppo_learned_ia_psc_seed${S}_pt_iter0300.pt --episodes 200 --test-seed 2000003 \
    --output-dir $ROOT/eval_iter0300 >> $LOG 2>&1
  say "seed${S} eval iter0300 done"
  DSH_COST_DUMP=outputs/dumps/armP_s${S}_swa3.json $PY experiments/evaluate_paper.py --method full \
    --checkpoint $D/swa3_iter0300.pt --episodes 200 --test-seed 2000003 \
    --output-dir $ROOT/eval_swa3 >> $LOG 2>&1
  say "seed${S} eval swa3 done"
done
say "ALL DONE"