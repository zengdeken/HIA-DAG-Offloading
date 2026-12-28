#!/bin/bash
# laneG.sh <CFG> <SEED> <GPU> <TAG>
# Generic single-arm lane: optional pretrain -> train 300 -> SWA3 -> eval(iter0300)+eval(swa3)
cd /root/autodl-tmp/phase4-revised
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
PY=/root/autodl-tmp/HGA/bin/python
LOG=outputs/today.log
say(){ echo "[$(date +%H:%M:%S)] $*" >> $LOG; }

CFG=$1; S=$2; GD=$3; TAG=$4
ROOT=outputs/$TAG
LANE="laneG_$TAG"
ENC=outputs/armF_pt_h64_seed$S/encoder.pt

rm -rf $ROOT/ckpt $ROOT/logs
mkdir -p $ROOT

if [ ! -f "$ENC" ]; then
  say "$LANE: pretrain encoder seed$S"
  CUDA_VISIBLE_DEVICES=$GD $PY -u experiments/pretrain_encoder.py --config $CFG \
    --seed $S --graphs 200 --epochs 50 --lr 1e-3 --device cuda \
    --out $ENC > $ROOT/pretrain.log 2>&1
  say "$LANE: pretrain done rc=$? -> $ENC"
fi

say "$LANE: $TAG train start (gpu$GD) cfg=$CFG"
CUDA_VISIBLE_DEVICES=$GD $PY -u experiments/train_psc.py --config $CFG --algo gat_ppo --coordinator learned \
  --seed $S --env-seed 3000001 --iters 300 --device cuda \
  --pretrained-encoder $ENC \
  --log-dir $ROOT/logs --checkpoint-dir $ROOT/ckpt > $ROOT/train.log 2>&1
say "$LANE: $TAG train done rc=$?"

D=$(ls -d $ROOT/ckpt/*/ 2>/dev/null | head -1)
if [ -z "$D" ]; then say "$LANE: $TAG NO CKPT"; exit 1; fi
BASE=$(basename $D)
$PY experiments/avg_ckpt.py --ckpt-dir $D --pattern "*_iter*.pt" --last 3 --out $D/swa3_iter0300.pt >> $LOG 2>&1
DSH_COST_DUMP=outputs/dumps/${TAG}_iter0300.json $PY experiments/evaluate_paper.py --method full \
  --checkpoint $D/${BASE}_iter0300.pt --episodes 200 --test-seed 2000003 \
  --output-dir $ROOT/eval_iter0300 >> $LOG 2>&1
DSH_COST_DUMP=outputs/dumps/${TAG}_swa3.json $PY experiments/evaluate_paper.py --method full \
  --checkpoint $D/swa3_iter0300.pt --episodes 200 --test-seed 2000003 \
  --output-dir $ROOT/eval_swa3 >> $LOG 2>&1
say "$LANE: $TAG ALL DONE"
