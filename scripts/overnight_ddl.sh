#!/usr/bin/env bash
# Overnight retrain: deadline-aware pair features, BOTH arms (fairness contract).
#   armV_ddl_seed{0..4}   : HIA with F_CAND 7->9 (post-decision + current slack)
#   dtodrl_ddl_seed{0..4} : DTODRL loc_head + the same 2 features (DTODRL_DEADLINE_FEAT=1)
# Everything else is byte-identical to the armT protocol:
#   same config, env-seed 3000001, 300 iters, 16 rollout episodes, per-seed
#   pretrained encoder, SWA3 averaging, frozen eval (200 eps, testseed 2000003),
#   dual checkpoint rule (iter0300 raw + swa3) and cost dumps.
set -u
cd /root/autodl-tmp/phase4-revised
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
PY=/root/autodl-tmp/HGA/bin/python
CFG=configs/conflict_stress_cost_armT_score128x3.yaml
LOG=outputs/overnight_ddl.log
say(){ echo "[$(date +%H:%M:%S)] $*" >> $LOG; }

train_hia(){
  local S=$1
  local TAG=armV_ddl_seed${S}
  local ROOT=outputs/$TAG
  say "HIA seed$S: start"
  rm -rf $ROOT; mkdir -p $ROOT
  $PY -u experiments/train_psc.py --config $CFG --algo gat_ppo --coordinator learned \
    --seed $S --env-seed 3000001 --iters 300 --device cuda \
    --pretrained-encoder outputs/armF_pt_h64_seed${S}/encoder.pt \
    --log-dir $ROOT/logs --checkpoint-dir $ROOT/ckpt > $ROOT/train.log 2>&1
  say "HIA seed$S: train rc=$?"
  local D=$(ls -d $ROOT/ckpt/*/ 2>/dev/null | head -1)
  if [ -z "$D" ]; then say "HIA seed$S: NO CKPT"; return 1; fi
  local BASE=$(basename $D)
  $PY experiments/avg_ckpt.py --ckpt-dir $D --pattern "*_iter*.pt" --last 3 \
    --out $D/swa3_iter0300.pt >> $LOG 2>&1
  DSH_COST_DUMP=outputs/dumps/${TAG}_iter0300.json $PY experiments/evaluate_paper.py \
    --method full --checkpoint $D/${BASE}_iter0300.pt --episodes 200 --test-seed 2000003 \
    --output-dir $ROOT/eval_iter0300 > $ROOT/eval_iter.log 2>&1
  DSH_COST_DUMP=outputs/dumps/${TAG}_swa3.json $PY experiments/evaluate_paper.py \
    --method full --checkpoint $D/swa3_iter0300.pt --episodes 200 --test-seed 2000003 \
    --output-dir $ROOT/eval_swa3 > $ROOT/eval_swa.log 2>&1
  say "HIA seed$S: eval done"
}

train_dtodrl(){
  local S=$1
  local TAG=dtodrl_ddl_seed${S}
  local ROOT=outputs/$TAG
  say "DTODRL+DDL seed$S: start"
  rm -rf $ROOT; mkdir -p $ROOT
  DTODRL_DEADLINE_FEAT=1 $PY -u experiments/train_dtodrl.py \
    --config configs/conflict_stress_cost_stable.yaml --seed $S --iters 300 \
    --rollout-episodes 16 --eval-every 10 --eval-episodes 20 \
    --checkpoint-every 25 --pretrain-graphs 200 --pretrain-epochs 50 \
    --reward cost --device cuda \
    --output-root $ROOT > $ROOT/train.log 2>&1
  say "DTODRL+DDL seed$S: train rc=$?"
  # locate the iter0300 checkpoint (train_dtodrl writes its own layout)
  local CK=$(find $ROOT -name '*iter0300.pt' | head -1)
  if [ -z "$CK" ]; then say "DTODRL+DDL seed$S: NO CKPT"; return 1; fi
  DTODRL_DEADLINE_FEAT=1 DSH_COST_DUMP=outputs/dumps/${TAG}_iter0300.json \
    $PY experiments/eval_dtodrl.py --config configs/conflict_stress_cost_stable.yaml \
    --checkpoint $CK --episodes 200 --device cuda \
    --output-dir $ROOT/eval_iter0300 > $ROOT/eval_iter.log 2>&1
  say "DTODRL+DDL seed$S: eval done"
}

case "$1" in
  hia)
    for s in 0 1 2 3 4; do train_hia $s; done
    say "HIA_DDL_ALL_DONE"
    ;;
  dtodrl)
    for s in 0 1 2 3 4; do train_dtodrl $s; done
    say "DTODRL_DDL_ALL_DONE"
    ;;
  *) echo "usage: overnight_ddl.sh {hia|dtodrl}"; exit 2 ;;
esac
