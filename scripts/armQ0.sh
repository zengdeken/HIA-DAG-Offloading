#!/bin/bash
cd /root/autodl-tmp/phase4-revised
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 NUMEXPR_NUM_THREADS=6
PY=/root/autodl-tmp/HGA/bin/python
LOG=outputs/today.log
say(){ echo "[$(date +%H:%M:%S)] $*" >> $LOG; }
CFG=configs/conflict_stress_cost_armQ_jointenc.yaml
say "armQ0 waiting for seed2 (2941)"
while kill -0 2941 2>/dev/null; do sleep 20; done
say "armQ0: seed2 train done, finishing its SWA+eval"
ROOT=outputs/armP_grad_envseed_seed2
D=$ROOT/ckpt/gat_ppo_learned_ia_psc_seed2_pt
$PY experiments/avg_ckpt.py --ckpt-dir $D --pattern "*_iter*.pt" --last 3 --out $D/swa3_iter0300.pt >> $LOG 2>&1
DSH_COST_DUMP=outputs/dumps/armP_s2_iter0300.json $PY experiments/evaluate_paper.py --method full \
  --checkpoint $D/gat_ppo_learned_ia_psc_seed2_pt_iter0300.pt --episodes 200 --test-seed 2000003 \
  --output-dir $ROOT/eval_iter0300 >> $LOG 2>&1
DSH_COST_DUMP=outputs/dumps/armP_s2_swa3.json $PY experiments/evaluate_paper.py --method full \
  --checkpoint $D/swa3_iter0300.pt --episodes 200 --test-seed 2000003 \
  --output-dir $ROOT/eval_swa3 >> $LOG 2>&1
say "armQ0: seed2 eval done, launching armQ seed0 on gpu0"
S=0
QROOT=outputs/armQ_jointenc_seed${S}
rm -rf $QROOT/ckpt $QROOT/logs
CUDA_VISIBLE_DEVICES=0 $PY -u experiments/train_psc.py --config $CFG --algo gat_ppo --coordinator learned \
  --seed $S --env-seed 3000001 --iters 300 --device cuda --pretrained-encoder outputs/armF_pt_h64_seed${S}/encoder.pt \
  --log-dir $QROOT/logs --checkpoint-dir $QROOT/ckpt > $QROOT/train.log 2>&1
say "armQ0 seed0 train done"
Q0=$QROOT/ckpt/gat_ppo_learned_ia_psc_seed${S}_pt
$PY experiments/avg_ckpt.py --ckpt-dir $Q0 --pattern "*_iter*.pt" --last 3 --out $Q0/swa3_iter0300.pt >> $LOG 2>&1
DSH_COST_DUMP=outputs/dumps/armQ_s0_iter0300.json $PY experiments/evaluate_paper.py --method full \
  --checkpoint $Q0/gat_ppo_learned_ia_psc_seed${S}_pt_iter0300.pt --episodes 200 --test-seed 2000003 \
  --output-dir $QROOT/eval_iter0300 >> $LOG 2>&1
DSH_COST_DUMP=outputs/dumps/armQ_s0_swa3.json $PY experiments/evaluate_paper.py --method full \
  --checkpoint $Q0/swa3_iter0300.pt --episodes 200 --test-seed 2000003 \
  --output-dir $QROOT/eval_swa3 >> $LOG 2>&1
say "armQ0 seed0 ALL DONE"