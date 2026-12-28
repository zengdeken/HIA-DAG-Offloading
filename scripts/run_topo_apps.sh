#!/bin/bash
# Topology families under an increasing number of concurrent applications.
# Same evaluators, checkpoints, episode count and test seed as scripts/run_gen_sweep2.sh;
# relative to the configs/gen_topo_*.yaml cells (n_apps = 4) only env.n_apps changes.
# Pre-registered design and hypotheses: outputs/scale2/gen_topo_apps/PREREGISTRATION.md
#   usage: run_topo_apps.sh jobs | run [NPAR] | one '<job>' | launch [NPAR]
# Output: outputs/scale2/gen_topo_apps/<config>/<method>_s<seed>/ ; logs in .../gen_topo_apps/logs/.
# Nothing is overwritten: a job whose summary JSON already exists is skipped.
ROOT=/root/autodl-tmp/phase4-revised
OVL=/root/autodl-tmp/overlay_rt
cd $ROOT || exit 1
PY=/root/autodl-tmp/HGA/bin/python
OUT=${GEN_OUT:-outputs/scale2/gen_topo_apps}
EP=${EP:-200}
TS=2000003
THREADS=${THREADS:-2}
mkdir -p $OUT/logs
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS CUDA_VISIBLE_DEVICES=""

FAMS="chain fft gauss montage epigenomics"
APPS="8 16 32"

armT()  { echo "$1__armT_s$2|||$PY experiments/evaluate_paper.py --method full --checkpoint outputs/armT_score128x3_seed$2/ckpt/gat_ppo_learned_ia_psc_seed$2_pt/swa3_iter0300.pt --config configs/$1.yaml --episodes $EP --test-seed $TS --output-dir $OUT/$1/armT_s$2"; }
dtod()  { echo "$1__dtodrl_s$2|||$PY experiments/eval_dtodrl.py --checkpoint outputs/strong_baselines_v2/dtodrl/cost/seed$2/checkpoints/dtodrl_seed${2}_iter0300.pt --config configs/$1.yaml --episodes $EP --test-seed $TS --output-dir $OUT/$1/dtodrl_s$2"; }
s2s()   { echo "$1__s2s_s$2|||$PY experiments/evaluate_strong_baseline.py --baseline s2s_drl --checkpoint outputs/strong_baselines_v1/s2s_drl/formal300/checkpoints/s2s_drl_seed$2/s2s_drl_seed${2}_iter0300.pt --config configs/$1.yaml --episodes $EP --test-seed $TS --output-dir $OUT/$1/s2s_s$2"; }
hgat()  { echo "$1__hgat_s$2|||$PY experiments/evaluate_hgat_ppo.py --checkpoint outputs/hgat_ppo_repro/ckpt/hgat_ppo_seed${2}_iter0300.pt --config configs/$1.yaml --episodes $EP --test-seed $TS --out $OUT/$1/hgat_s$2 --overwrite"; }
mappo() { echo "$1__mappo_s$2|||$PY experiments/evaluate_flat_paper.py --algo mappo --checkpoint outputs/checkpoints/mappo_formal/mappo/seed$2/mappo_seed${2}_iter0300.pt --config configs/$1.yaml --episodes $EP --test-seed $TS --output-dir $OUT/$1/mappo_s$2"; }
marl()  { echo "$1__marlmsr_s$2|||$PY experiments/evaluate_paper.py --method gat --checkpoint outputs/marlmsr_seed$2/checkpoints/gat_ppo_psc_seed$2/gat_ppo_psc_seed${2}_iter0300.pt --config configs/$1.yaml --episodes $EP --test-seed $TS --output-dir $OUT/$1/marlmsr_s$2"; }
rule()  { echo "$1__rule_$2|||$PY $OVL/eval_rules_faithful.py --root $ROOT --config configs/$1.yaml --policy $2 --episodes $EP --test-seed $TS --output-dir $OUT/$1/rule_$2"; }

jobs() {
  for f in $FAMS; do for a in $APPS; do
    c=gen_topo_${f}_a$a
    for s in 0 1 2 3 4; do armT "$c" "$s"; dtod "$c" "$s"; s2s "$c" "$s"; hgat "$c" "$s"; mappo "$c" "$s"; marl "$c" "$s"; done
    for p in heft cpop peft dls dpls least_loaded nearest_edge local_only cloud_only; do rule "$c" "$p"; done
  done; done
}

one() {
  local line=$1 name=${1%%|||*} cmd=${1#*|||}
  local dir; dir=$(echo "$cmd" | grep -o -E -- "--output-dir [^ ]+|--out [^ ]+" | awk '{print $2}')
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
    nohup setsid bash scripts/run_topo_apps.sh run "${2:-8}" >/dev/null 2>&1 & disown
    sleep 1; echo "launched: $(bash scripts/run_topo_apps.sh jobs | wc -l) jobs, ${2:-8} in parallel" ;;
  *) echo "usage: $0 jobs|launch [NPAR]|one '<job>'"; exit 2 ;;
esac
