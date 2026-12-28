#!/bin/bash
# armT trained on a single topology family: one dedicated model per family.
# Same pipeline as scripts/run_topomix_train.sh (per-seed encoder pre-training, 300 PPO
# iterations, SWA-3 of the last three checkpoints); only the config differs. Training runs on
# CPU, which was measured to be faster than the shared GPU for this model.
#   usage: run_topo_dedicated_train.sh <FAMILY> <SEED>
# Output: outputs/armT_topo_<FAMILY>_seed<SEED>/{pt,logs,ckpt,train.log}
# Progress: outputs/armT_topo_train.log
set -u
cd /root/autodl-tmp/phase4-revised || exit 1
F=$1
S=$2
PY=/root/autodl-tmp/HGA/bin/python
export OMP_NUM_THREADS=${THREADS:-2} MKL_NUM_THREADS=${THREADS:-2} OPENBLAS_NUM_THREADS=${THREADS:-2} CUDA_VISIBLE_DEVICES=""
CFG=configs/conflict_stress_cost_armT_topo_$F.yaml
ROOT=outputs/armT_topo_${F}_seed$S
LOG=outputs/armT_topo_train.log
say(){ echo "[$(date '+%F %T')] $F seed $S: $*" >> $LOG; }
if [ -e "$ROOT" ]; then echo "refuse: $ROOT already exists" >&2; exit 3; fi
mkdir -p "$ROOT/pt"
say "pretrain start"
$PY experiments/pretrain_encoder.py --config $CFG --seed $S --graphs 200 --epochs 50 --device cpu \
  --out $ROOT/pt/encoder.pt > $ROOT/pt/pretrain.log 2>&1 || { say "pretrain FAILED"; exit 1; }
say "train start (300 iterations, cpu)"
$PY -u experiments/train_psc.py --config $CFG --algo gat_ppo --coordinator learned \
  --seed $S --env-seed 3000001 --iters 300 --device cpu --pretrained-encoder $ROOT/pt/encoder.pt \
  --log-dir $ROOT/logs --checkpoint-dir $ROOT/ckpt > $ROOT/train.log 2>&1 || { say "train FAILED"; exit 1; }
D=$(ls -d $ROOT/ckpt/*/ | head -1)
$PY experiments/avg_ckpt.py --ckpt-dir $D --pattern "*_iter*.pt" --last 3 --out $D/swa3_iter0300.pt >> $LOG 2>&1 || { say "swa FAILED"; exit 1; }
say "ALL DONE (swa3_iter0300.pt written)"
