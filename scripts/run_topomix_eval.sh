#!/bin/bash
# Evaluates the topology-mixture-trained armTMix (swa3 of the last three checkpoints) on the
# topology cells and on the main protocol. Evaluators, episode count and test seed are those of
# scripts/run_gen_sweep2.sh; nothing existing is overwritten.
# Pre-registered plan: outputs/armTMix_PREREGISTRATION.md
#   usage: run_topomix_eval.sh jobs | run [NPAR] | one '<job>' | launch [NPAR]
# Output: outputs/armTMix_eval/<config>/armT_s<seed>/ ; logs in outputs/armTMix_eval/logs/.
ROOT=/root/autodl-tmp/phase4-revised
cd $ROOT || exit 1
PY=/root/autodl-tmp/HGA/bin/python
OUT=${GEN_OUT:-outputs/armTMix_eval}
EP=${EP:-200}
TS=2000003
THREADS=${THREADS:-2}
mkdir -p $OUT/logs
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS CUDA_VISIBLE_DEVICES=""

FAMS="chain fft gauss montage epigenomics"

job() { echo "$1__armT_s$2|||$PY experiments/evaluate_paper.py --method full --checkpoint outputs/armTMix_seed$2/ckpt/gat_ppo_learned_ia_psc_seed$2_pt/swa3_iter0300.pt --config configs/$1.yaml --episodes $EP --test-seed $TS --output-dir $OUT/$1/armT_s$2"; }

jobs() {
  for s in 0 1 2 3 4; do job conflict_stress_cost_stable $s; done
  for f in $FAMS; do
    for s in 0 1 2 3 4; do job gen_topo_$f $s; done
    for a in 8 16 32; do for s in 0 1 2 3 4; do job gen_topo_${f}_a$a $s; done; done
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
    nohup setsid bash scripts/run_topomix_eval.sh run "${2:-8}" >/dev/null 2>&1 & disown
    sleep 1; echo "launched: $(bash scripts/run_topomix_eval.sh jobs | wc -l) jobs, ${2:-8} in parallel" ;;
  *) echo "usage: $0 jobs|launch [NPAR]|one '<job>'"; exit 2 ;;
esac
