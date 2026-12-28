#!/bin/bash
# Parameter sweeps + zero-shot generalization with armT (swa3, 5 seeds) as the main method.
# Same 15 evaluation configs as scripts/run_sweeps.sh + scripts/run_gen_evals.sh, same commands.
#   usage: run_gen_sweep2.sh jobs           print the job list (one "name|||command" per line)
#          run_gen_sweep2.sh run [NPAR]     run all jobs, NPAR in parallel (default 8)
#          run_gen_sweep2.sh one '<job>'    run one job line
#          run_gen_sweep2.sh launch [NPAR]  detach `run`
# Output: outputs/scale2/gen/<config>/<method>_s<seed>/ ; logs in outputs/scale2/gen/logs/.
# Nothing is overwritten: a job whose summary JSON already exists is skipped.
ROOT=/root/autodl-tmp/phase4-revised
OVL=/root/autodl-tmp/overlay_rt
cd $ROOT || exit 1
PY=/root/autodl-tmp/HGA/bin/python
OUT=${GEN_OUT:-outputs/scale2/gen}
EP=${EP:-200}
TS=2000003
mkdir -p $OUT/logs
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 CUDA_VISIBLE_DEVICES=""   # CPU: measured ~10x faster than a shared GPU for these models

# every config; fixed-dimension action heads (DTODRL / S2S / HGAT-PPO) only where n_edges == 3
CFGS_SWEEP="sw_bw05 sw_bw20 sw_q2 sw_q4 sw_dl_tight sw_dl_loose"
CFGS_TOPO="gen_topo_fft gen_topo_gauss gen_topo_montage gen_topo_epigenomics gen_topo_chain"
CFGS_NEDGE="gen_srv5 gen_srv8"
CFGS_ALL="gen_scale300 gen_scale200 $CFGS_NEDGE $CFGS_TOPO $CFGS_SWEEP"   # heavy first

armT()  { echo "$1__armT_s$2|||$PY experiments/evaluate_paper.py --method full --checkpoint outputs/armT_score128x3_seed$2/ckpt/gat_ppo_learned_ia_psc_seed$2_pt/swa3_iter0300.pt --config configs/$1.yaml --episodes $EP --test-seed $TS --output-dir $OUT/$1/armT_s$2"; }
dtod()  { echo "$1__dtodrl_s$2|||$PY experiments/eval_dtodrl.py --checkpoint outputs/strong_baselines_v2/dtodrl/cost/seed$2/checkpoints/dtodrl_seed${2}_iter0300.pt --config configs/$1.yaml --episodes $EP --test-seed $TS --output-dir $OUT/$1/dtodrl_s$2"; }
s2s()   { echo "$1__s2s_s$2|||$PY experiments/evaluate_strong_baseline.py --baseline s2s_drl --checkpoint outputs/strong_baselines_v1/s2s_drl/formal300/checkpoints/s2s_drl_seed$2/s2s_drl_seed${2}_iter0300.pt --config configs/$1.yaml --episodes $EP --test-seed $TS --output-dir $OUT/$1/s2s_s$2"; }
hgat()  { echo "$1__hgat_s$2|||$PY experiments/evaluate_hgat_ppo.py --checkpoint outputs/hgat_ppo_repro/ckpt/hgat_ppo_seed${2}_iter0300.pt --config configs/$1.yaml --episodes $EP --test-seed $TS --out $OUT/$1/hgat_s$2 --overwrite"; }
mappo() { echo "$1__mappo_s$2|||$PY experiments/evaluate_flat_paper.py --algo mappo --checkpoint outputs/checkpoints/mappo_formal/mappo/seed$2/mappo_seed${2}_iter0300.pt --config configs/$1.yaml --episodes $EP --test-seed $TS --output-dir $OUT/$1/mappo_s$2"; }
marl()  { echo "$1__marlmsr_s$2|||$PY experiments/evaluate_paper.py --method gat --checkpoint outputs/marlmsr_seed$2/checkpoints/gat_ppo_psc_seed$2/gat_ppo_psc_seed${2}_iter0300.pt --config configs/$1.yaml --episodes $EP --test-seed $TS --output-dir $OUT/$1/marlmsr_s$2"; }
rule()  { echo "$1__rule_$2|||$PY $OVL/eval_rules_faithful.py --root $ROOT --config configs/$1.yaml --policy $2 --episodes $EP --test-seed $TS --output-dir $OUT/$1/rule_$2"; }

jobs() {
  for c in $CFGS_ALL; do for s in 0 1 2 3 4; do armT "$c" "$s"; done; done
  for c in $CFGS_TOPO $CFGS_SWEEP; do
    for s in 0 1 2 3 4; do dtod "$c" "$s"; s2s "$c" "$s"; hgat "$c" "$s"; mappo "$c" "$s"; marl "$c" "$s"; done
  done
  for c in gen_scale300 gen_scale200; do for s in 0 1 2 3 4; do dtod "$c" "$s"; s2s "$c" "$s"; hgat "$c" "$s"; mappo "$c" "$s"; marl "$c" "$s"; done; done
  for c in $CFGS_ALL; do
    for p in heft cpop peft dls dpls least_loaded nearest_edge local_only cloud_only; do rule "$c" "$p"; done
  done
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
    nohup setsid bash scripts/run_gen_sweep2.sh run "${2:-8}" >/dev/null 2>&1 & disown
    sleep 1; echo "launched: $(bash scripts/run_gen_sweep2.sh jobs | wc -l) jobs, ${2:-8} in parallel" ;;
  *) echo "usage: $0 jobs|launch [NPAR]|one '<job>'"; exit 2 ;;
esac
