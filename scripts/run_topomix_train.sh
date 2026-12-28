#!/bin/bash
# armTMix: the armT pipeline (per-seed encoder pre-training, 300 PPO iterations, SWA-3
# of the last three checkpoints) trained on a mixture of topology families.
# The commands are those of scripts/run_armF_seeds.sh and scripts/laneT2.sh;
# only the config differs (configs/conflict_stress_cost_armT_topomix.yaml).
#   usage: run_topomix_train.sh <SEED>
# Output: outputs/armTMix_seed<SEED>/{pt,logs,ckpt,train.log}; progress in outputs/armTMix_train.log.
set -u
cd /root/autodl-tmp/phase4-revised || exit 1
S=$1
PY=/root/autodl-tmp/HGA/bin/python
export OMP_NUM_THREADS=${THREADS:-3} MKL_NUM_THREADS=${THREADS:-3} OPENBLAS_NUM_THREADS=${THREADS:-3}
CFG=configs/conflict_stress_cost_armT_topomix.yaml
ROOT=outputs/armTMix_seed$S
LOG=outputs/armTMix_train.log
say(){ echo "[$(date '+%F %T')] seed $S: $*" >> $LOG; }
if [ -e "$ROOT" ]; then echo "refuse: $ROOT already exists" >&2; exit 3; fi
mkdir -p "$ROOT/pt"
say "pretrain start"
CUDA_VISIBLE_DEVICES=0 $PY experiments/pretrain_encoder.py --config $CFG --seed $S --graphs 200 --epochs 50 \
  --out $ROOT/pt/encoder.pt > $ROOT/pt/pretrain.log 2>&1 || { say "pretrain FAILED"; exit 1; }
say "train start (300 iterations)"
CUDA_VISIBLE_DEVICES=0 $PY -u experiments/train_psc.py --config $CFG --algo gat_ppo --coordinator learned \
  --seed $S --env-seed 3000001 --iters 300 --device cuda --pretrained-encoder $ROOT/pt/encoder.pt \
  --log-dir $ROOT/logs --checkpoint-dir $ROOT/ckpt > $ROOT/train.log 2>&1 || { say "train FAILED"; exit 1; }
D=$(ls -d $ROOT/ckpt/*/ | head -1)
$PY experiments/avg_ckpt.py --ckpt-dir $D --pattern "*_iter*.pt" --last 3 --out $D/swa3_iter0300.pt >> $LOG 2>&1 || { say "swa FAILED"; exit 1; }
say "ALL DONE (swa3_iter0300.pt written)"
