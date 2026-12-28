#!/bin/bash
# Evaluates the dedicated DTODRL and HIA models on their own family, with the SAME two weight
# rules for both methods: the raw iteration-300 checkpoint and the average of the last three
# checkpoints (swa3). Evaluator settings follow scripts/run_gen_sweep2.sh.
# The 4- and 8-application cells are listed first; 16 and 32 are evaluated as well and archived.
#   usage: run_dtodrl_topo_eval.sh jobs | run [NPAR] | one '<job>' | launch [NPAR]
# Output: outputs/dtodrl_topo_eval/<family>/<config>/{dtodrl_s<seed>_{raw,swa3}, armT_s<seed>_raw}/
ROOT=/root/autodl-tmp/phase4-revised
cd $ROOT || exit 1
PY=/root/autodl-tmp/HGA/bin/python
OUT=${GEN_OUT:-outputs/dtodrl_topo_eval}
EP=${EP:-200}
TS=2000003
THREADS=${THREADS:-2}
mkdir -p $OUT/logs
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS CUDA_VISIBLE_DEVICES=""

FAMS="chain fft gauss montage epigenomics"

d_job() {  # family config seed weighting checkpoint
  echo "$1__$2__dtodrl_s$3_$4|||$PY experiments/eval_dtodrl.py --checkpoint $5 --config configs/$2.yaml --episodes $EP --test-seed $TS --output-dir $OUT/$1/$2/dtodrl_s$3_$4"; }
h_job() {  # family config seed
  echo "$1__$2__armT_s$3_raw|||$PY experiments/evaluate_paper.py --method full --checkpoint outputs/armT_topo_$1_seed$3/ckpt/gat_ppo_learned_ia_psc_seed$3_pt/gat_ppo_learned_ia_psc_seed$3_pt_iter0300.pt --config configs/$2.yaml --episodes $EP --test-seed $TS --output-dir $OUT/$1/$2/armT_s$3_raw"; }

jobs() {
  for f in $FAMS; do
    for a in "" _a8 _a16 _a32; do
      c=gen_topo_${f}${a}
      for s in 0 1 2 3 4; do
        d_job $f $c $s raw outputs/dtodrl_topo/$f/seed$s/checkpoints/dtodrl_seed${s}_iter0300.pt
        d_job $f $c $s swa3 outputs/dtodrl_topo/$f/seed$s/checkpoints/dtodrl_seed${s}_swa3_iter0300.pt
        h_job $f $c $s
      done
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

case "$1" in
  jobs) jobs ;;
  run)  bash "$0" jobs | xargs -d '\n' -P "${2:-8}" -I{} bash "$0" one '{}'; echo "ALL DONE $(date +%H:%M:%S)" >> $OUT/logs/progress.log ;;
  one)  one "$2" ;;
  launch)
    nohup setsid bash scripts/run_dtodrl_topo_eval.sh run "${2:-8}" >/dev/null 2>&1 & disown
    sleep 1; echo "launched: $(bash scripts/run_dtodrl_topo_eval.sh jobs | wc -l) jobs, ${2:-8} in parallel" ;;
  *) echo "usage: $0 jobs|launch [NPAR]|one '<job>'"; exit 2 ;;
esac
