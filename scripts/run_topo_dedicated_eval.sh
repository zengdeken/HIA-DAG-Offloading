#!/bin/bash
# Evaluates each dedicated model (armT trained on one topology family) on its own family at
# 4, 8, 16 and 32 concurrent applications. Evaluator, episode count and test seed are those of
# scripts/run_gen_sweep2.sh; nothing existing is overwritten.
#   usage: run_topo_dedicated_eval.sh jobs | run [NPAR] | one '<job>' | launch [NPAR]
# Output: outputs/armT_topo_eval/<family>/<config>/armT_s<seed>/ ; logs in outputs/armT_topo_eval/logs/.
ROOT=/root/autodl-tmp/phase4-revised
cd $ROOT || exit 1
PY=/root/autodl-tmp/HGA/bin/python
OUT=${GEN_OUT:-outputs/armT_topo_eval}
EP=${EP:-200}
TS=2000003
THREADS=${THREADS:-2}
mkdir -p $OUT/logs
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS CUDA_VISIBLE_DEVICES=""

FAMS="chain fft gauss montage epigenomics"

job() { echo "$2__armT_s$3|||$PY experiments/evaluate_paper.py --method full --checkpoint outputs/armT_topo_$1_seed$3/ckpt/gat_ppo_learned_ia_psc_seed$3_pt/swa3_iter0300.pt --config configs/$2.yaml --episodes $EP --test-seed $TS --output-dir $OUT/$1/$2/armT_s$3"; }

jobs() {
  for f in $FAMS; do
    for s in 0 1 2 3 4; do job $f gen_topo_$f $s; done
    for a in 8 16 32; do for s in 0 1 2 3 4; do job $f gen_topo_${f}_a$a $s; done; done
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

case "$1" in
  jobs) jobs ;;
  run)  bash "$0" jobs | xargs -d '\n' -P "${2:-8}" -I{} bash "$0" one '{}'; echo "ALL DONE $(date +%H:%M:%S)" >> $OUT/logs/progress.log ;;
  one)  one "$2" ;;
  launch)
    nohup setsid bash scripts/run_topo_dedicated_eval.sh run "${2:-8}" >/dev/null 2>&1 & disown
    sleep 1; echo "launched: $(bash scripts/run_topo_dedicated_eval.sh jobs | wc -l) jobs, ${2:-8} in parallel" ;;
  *) echo "usage: $0 jobs|launch [NPAR]|one '<job>'"; exit 2 ;;
esac
