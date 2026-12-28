#!/bin/bash
cd /root/autodl-tmp/phase4-revised
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 NUMEXPR_NUM_THREADS=6
PY=/root/autodl-tmp/HGA/bin/python
CFG=configs/conflict_stress_cost_full_v3_dtodrl_sched_grad.yaml
LOG=outputs/today.log
say(){ echo "[$(date +%H:%M:%S)] $*" >> $LOG; }
SEED2PID=2941
say "streamA waiting for seed2 (pid $SEED2PID)"
while kill -0 $SEED2PID 2>/dev/null; do sleep 20; done
say "streamA seed2 train finished"
for S in 2 4; do
  ROOT=outputs/armP_grad_envseed_seed${S}
  if [ "$S" = "4" ]; then
    rm -rf $ROOT/ckpt $ROOT/logs
    say "streamA seed4 train start (gpu0)"
    CUDA_VISIBLE_DEVICES=0 $PY -u experiments/train_psc.py --config $CFG --algo gat_ppo --coordinator learned \
      --seed $S --env-seed 3000001 --iters 300 --device cuda --pretrained-encoder outputs/armF_pt_h64_seed${S}/encoder.pt \
      --log-dir $ROOT/logs --checkpoint-dir $ROOT/ckpt > $ROOT/train.log 2>&1
    say "streamA seed4 train done"
  fi
  D=$ROOT/ckpt/gat_ppo_learned_ia_psc_seed${S}_pt
  $PY experiments/avg_ckpt.py --ckpt-dir $D --pattern "*_iter*.pt" --last 3 --out $D/swa3_iter0300.pt >> $LOG 2>&1
  DSH_COST_DUMP=outputs/dumps/armP_s${S}_iter0300.json $PY experiments/evaluate_paper.py --method full \
    --checkpoint $D/gat_ppo_learned_ia_psc_seed${S}_pt_iter0300.pt --episodes 200 --test-seed 2000003 \
    --output-dir $ROOT/eval_iter0300 >> $LOG 2>&1
  say "streamA seed${S} eval iter0300 done"
  DSH_COST_DUMP=outputs/dumps/armP_s${S}_swa3.json $PY experiments/evaluate_paper.py --method full \
    --checkpoint $D/swa3_iter0300.pt --episodes 200 --test-seed 2000003 \
    --output-dir $ROOT/eval_swa3 >> $LOG 2>&1
  say "streamA seed${S} eval swa3 done"
done
say "streamA ALL DONE"