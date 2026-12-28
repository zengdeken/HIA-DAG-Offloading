#!/bin/bash
# Baseline re-evaluation under the frozen protocol (4 apps, test_seed 2000003, 200 episodes, iter0300).
#   rules : faithful list schedulers via overlay_rt (single reset per episode = same stream as the learned rows)
#   seeds : S2S-DRL / MAPPO / MARLM-SR / HGAT-PPO, one worker per training seed, existing iter0300 checkpoints
# All output goes to outputs/scale2/ (eval/ and logs/); nothing existing is overwritten.
# Everything runs on CPU (CUDA hidden): these models are tiny and CPU was faster than the GPU at 4 apps.
ROOT=/root/autodl-tmp/phase4-revised
OVL=/root/autodl-tmp/overlay_rt
cd $ROOT || exit 1
PY=/root/autodl-tmp/HGA/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=""
OUT=outputs/scale2
MODE=${1:-launch}
EP=${EP:-200}
SUB=$OUT/eval; LOG=$OUT/logs
[ "$MODE" = "smoke" ] && { EP=3; SUB=$OUT/smoke/eval; LOG=$OUT/smoke/logs; }
mkdir -p "$SUB" "$LOG"

run_eval() {
  local name=$1; shift
  if [ -s "$LOG/$name.ok" ]; then echo "[skip] $name" >> "$LOG/bl2_worker_$WID.log"; return 0; fi
  echo "[$(date +%H:%M:%S)] start $name" >> "$LOG/bl2_worker_$WID.log"
  "$@" > "$LOG/$name.log" 2>&1
  local rc=$?
  echo "[$(date +%H:%M:%S)] done  $name rc=$rc" >> "$LOG/bl2_worker_$WID.log"
  [ $rc -eq 0 ] && touch "$LOG/$name.ok"
  return 0
}

rules() {
  WID=rules
  for P in local_only cloud_only nearest_edge least_loaded heft peft cpop dls dpls heft_legacy; do
    DSH_COST_DUMP=$SUB/rule_${P}_dump.json run_eval rule_$P \
      $PY $OVL/eval_rules_faithful.py --root $ROOT --policy $P --episodes $EP --test-seed 2000003 --output-dir $SUB/rule_$P
  done
  echo "[$(date +%H:%M:%S)] RULES ALL DONE" >> "$LOG/bl2_worker_$WID.log"
}

seed() {
  WID=seed$1; local S=$1
  local S2=outputs/strong_baselines_v1/s2s_drl/formal300/checkpoints/s2s_drl_seed$S/s2s_drl_seed${S}_iter0300.pt
  local MP=outputs/checkpoints/mappo_formal/mappo/seed$S/mappo_seed${S}_iter0300.pt
  local MS=outputs/marlmsr_seed$S/checkpoints/gat_ppo_psc_seed$S/gat_ppo_psc_seed${S}_iter0300.pt
  local HG=outputs/hgat_ppo_repro/ckpt/hgat_ppo_seed${S}_iter0300.pt
  run_eval s2s_s$S $PY experiments/evaluate_strong_baseline.py --baseline s2s_drl --checkpoint $S2 \
    --episodes $EP --test-seed 2000003 --device cpu --output-dir $SUB/s2s_s$S
  run_eval mappo_s$S $PY experiments/evaluate_flat_paper.py --algo mappo --checkpoint $MP \
    --episodes $EP --test-seed 2000003 --device cpu --output-dir $SUB/mappo_s$S
  run_eval marlmsr_s$S $PY experiments/evaluate_paper.py --method gat --checkpoint $MS \
    --episodes $EP --test-seed 2000003 --device cpu --output-dir $SUB/marlmsr_s$S
  run_eval hgat_s$S $PY experiments/evaluate_hgat_ppo.py --checkpoint $HG \
    --config configs/conflict_stress_cost_stable.yaml --episodes $EP --test-seed 2000003 --device cpu --out $SUB/hgat_s$S --overwrite
  echo "[$(date +%H:%M:%S)] SEED $S ALL DONE" >> "$LOG/bl2_worker_$WID.log"
}

case "$MODE" in
  rules) rules ;;
  seed)  seed $2 ;;
  smoke)
    WID=smoke
    P=heft; EP=$EP
    run_eval smoke_rule_heft $PY $OVL/eval_rules_faithful.py --root $ROOT --policy heft --episodes $EP --test-seed 2000003 --output-dir $SUB/rule_heft
    seed 0
    echo "== smoke results"; cat $LOG/smoke_*.log | grep -v -E "^\s+[0-9]+/[0-9]+ episodes" | tail -60
    ;;
  launch)
    nohup setsid bash scripts/run_baselines2.sh rules >/dev/null 2>&1 & disown
    for S in 0 1 2 3 4; do nohup setsid bash scripts/run_baselines2.sh seed $S >/dev/null 2>&1 & disown; sleep 2; done
    sleep 2; ps -eo pid,etime,args | grep "run_baselines2.sh" | grep -v grep | cut -c1-100
    ;;
  *) echo "usage: $0 smoke|launch|rules|seed <S>"; exit 2 ;;
esac
