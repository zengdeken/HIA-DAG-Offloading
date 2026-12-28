#!/bin/bash
# Diversity-training experiment, stage 1.
# Pre-registered in outputs/scale2/gen_topo_dt/PREREGISTRATION.md.
#
# Trains armT with env.topology_mix [diamond, random] for seeds 0-4 using the recipe of
# scripts/laneT2.sh (same pre-trained encoder, environment seed, iteration count and device),
# averages the last three checkpoints, then evaluates zero-shot on the five unseen topology
# families at 4/8/16/32 concurrent applications and on the main protocol (diamond only).
#   usage: run_topo_dt_stage1.sh launch     detach the whole pipeline (train, average, evaluate)
#          run_topo_dt_stage1.sh jobs       print the evaluation job list
#          run_topo_dt_stage1.sh one '<job>'
#          run_topo_dt_stage1.sh status
# Outputs: outputs/armTdt_score128x3_seed<S>/{train.log,ckpt,logs,eval_swa3}
#          outputs/scale2/gen_topo_dt/<config>/armTdt_s<S>/ ; logs in outputs/scale2/gen_topo_dt/logs/
ROOT=/root/autodl-tmp/phase4-revised
cd $ROOT || exit 1
PY=/root/autodl-tmp/HGA/bin/python
CFG=configs/conflict_stress_cost_armT_score128x3_dt.yaml
OUT=outputs/scale2/gen_topo_dt
mkdir -p $OUT/logs
tag() { echo outputs/armTdt_score128x3_seed$1; }

train() {
  export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 NUMEXPR_NUM_THREADS=3
  for S in 0 1 2 3 4; do
    R=$(tag $S); mkdir -p $R
    ( echo "start $(date +%H:%M:%S) seed $S" >> $OUT/logs/train.log
      $PY -u experiments/train_psc.py --config $CFG --algo gat_ppo --coordinator learned \
        --seed $S --env-seed 3000001 --iters 300 --device cuda \
        --pretrained-encoder outputs/armF_pt_h64_seed$S/encoder.pt \
        --log-dir $R/logs --checkpoint-dir $R/ckpt > $R/train.log 2>&1
      echo "done  $(date +%H:%M:%S) seed $S rc=$?" >> $OUT/logs/train.log ) &
  done
  wait
  echo "TRAIN DONE $(date +%H:%M:%S)" >> $OUT/logs/train.log
}

ckpt() { local D; D=$(ls -d $(tag $1)/ckpt/*/ 2>/dev/null | head -1); echo ${D}swa3_iter0300.pt; }

avg() {
  for S in 0 1 2 3 4; do
    D=$(dirname $(ckpt $S))/
    $PY experiments/avg_ckpt.py --ckpt-dir $D --pattern "*_iter*.pt" --last 3 --out $D/swa3_iter0300.pt >> $OUT/logs/avg.log 2>&1
    echo "averaged seed $S rc=$?" >> $OUT/logs/avg.log
  done
  echo "AVG DONE $(date +%H:%M:%S)" >> $OUT/logs/avg.log
}

topo() {
  echo "$1__armTdt_s$2|||$PY experiments/evaluate_paper.py --method full --checkpoint $(ckpt $2) --config configs/$1.yaml --episodes 200 --test-seed 2000003 --output-dir $OUT/$1/armTdt_s$2"
}
mainp() {
  echo "main_protocol__armTdt_s$1|||$PY experiments/evaluate_paper.py --method full --checkpoint $(ckpt $1) --config configs/conflict_stress_cost_stable.yaml --episodes 200 --test-seed 2000003 --output-dir $(tag $1)/eval_swa3"
}

jobs() {
  for S in 0 1 2 3 4; do
    mainp $S
    for f in chain fft gauss montage epigenomics; do
      topo gen_topo_$f $S
      for a in 8 16 32; do topo gen_topo_${f}_a$a $S; done
    done
  done
}

one() {
  local line=$1 name=${1%%|||*} cmd=${1#*|||}
  local dir; dir=$(echo "$cmd" | grep -o -E -- "--output-dir [^ ]+" | awk '{print $2}')
  if [ -n "$dir" ] && ls "$dir"/*_summary.json >/dev/null 2>&1; then echo "skip  $(date +%H:%M:%S) $name" >> $OUT/logs/progress.log; return 0; fi
  echo "start $(date +%H:%M:%S) $name" >> $OUT/logs/progress.log
  bash -c "$cmd" > "$OUT/logs/$name.log" 2>&1
  local rc=$?
  echo "done  $(date +%H:%M:%S) $name rc=$rc" >> $OUT/logs/progress.log
}

all() {
  train
  avg
  export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
  bash "$0" jobs | xargs -d '\n' -P 12 -I{} bash "$0" one '{}'
  echo "ALL DONE $(date +%H:%M:%S)" >> $OUT/logs/progress.log
}

case "$1" in
  all) all ;;
  jobs) jobs ;;
  one) one "$2" ;;
  status) tail -4 $OUT/logs/train.log $OUT/logs/avg.log $OUT/logs/progress.log 2>/dev/null ;;
  launch)
    nohup setsid bash "$0" all > $OUT/logs/driver.log 2>&1 & disown
    sleep 1; echo "launched stage 1 (train 5 seeds, average, evaluate)" ;;
  *) echo "usage: $0 launch|jobs|one '<job>'|status"; exit 2 ;;
esac
