#!/bin/bash
# DTODRL trained on a single topology family: the comparison partner of the dedicated HIA models
# (scripts/run_topo_dedicated_train.sh). The training command is the one in run_dtodrl_v2.sh;
# only the config, the output root and the device differ. CPU is used for both methods.
# After training, the last three checkpoints are averaged (SWA-3), the rule applied to HIA.
#   usage: run_dtodrl_topo_train.sh <FAMILY> <SEED>
# Output: outputs/dtodrl_topo/<FAMILY>/seed<SEED>/ ; progress in outputs/dtodrl_topo_train.log
set -u
cd /root/autodl-tmp/phase4-revised || exit 1
F=$1
S=$2
PY=/root/autodl-tmp/HGA/bin/python
export OMP_NUM_THREADS=${THREADS:-2} MKL_NUM_THREADS=${THREADS:-2} OPENBLAS_NUM_THREADS=${THREADS:-2} CUDA_VISIBLE_DEVICES=""
ROOT=outputs/dtodrl_topo/$F
LOG=outputs/dtodrl_topo_train.log
say(){ echo "[$(date '+%F %T')] $F seed $S: $*" >> $LOG; }
if [ -e "$ROOT/seed$S" ]; then echo "refuse: $ROOT/seed$S already exists" >&2; exit 3; fi
mkdir -p "$ROOT"
say "train start (encoder pre-training + 300 iterations, cpu)"
$PY experiments/train_dtodrl.py --config configs/dtodrl_topo_$F.yaml --seed $S --iters 300 \
  --rollout-episodes 16 --eval-every 10 --eval-episodes 20 --checkpoint-every 25 \
  --pretrain-graphs 200 --pretrain-epochs 50 --reward cost --device cpu \
  --output-root $ROOT > $ROOT/seed$S.log 2>&1 || { say "train FAILED"; exit 1; }
D=$ROOT/seed$S/checkpoints/
$PY experiments/avg_ckpt.py --ckpt-dir $D --pattern "*_iter*.pt" --last 3 --out $D/dtodrl_seed${S}_swa3_iter0300.pt >> $LOG 2>&1 || { say "swa FAILED"; exit 1; }
say "ALL DONE (iter0300 and swa3 written)"
