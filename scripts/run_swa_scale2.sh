#!/bin/bash
# Stage 1: DTODRL SWA3 (iter 250/275/300 averaged) at 4 apps, 200 episodes, plus a raw iter0300 re-check.
# Stage 2: cross-scale zero-shot, armT swa3 x5 seeds vs DTODRL iter0300 x5 seeds, 10/20/40 apps, 200 episodes.
# All outputs go to outputs/scale2/ and outputs/dumps/{dtodrlswa,sc2}_*; nothing existing is overwritten.
ROOT=/root/autodl-tmp/phase4-revised
cd $ROOT || exit 1
PY=/root/autodl-tmp/HGA/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
OUT=outputs/scale2
mkdir -p $OUT/logs $OUT/dtodrl_swa $OUT/eval

run_eval() {
  local name=$1 dump=$2; shift 2
  if [ -s "outputs/dumps/$dump" ]; then echo "[skip] $name" >> $OUT/logs/worker_$WID.log; return 0; fi
  echo "[$(date +%H:%M:%S)] start $name" >> $OUT/logs/worker_$WID.log
  DSH_COST_DUMP=outputs/dumps/$dump "$@" >> $OUT/logs/$name.log 2>&1
  local rc=$?
  echo "[$(date +%H:%M:%S)] done  $name rc=$rc" >> $OUT/logs/worker_$WID.log
  return $rc
}

worker() {
  WID=$1; S=$2
  D=outputs/strong_baselines_v2/dtodrl/cost/seed$S/checkpoints
  SWA=$OUT/dtodrl_swa/dtodrl_seed${S}_swa3.pt
  if [ ! -s $SWA ]; then
    $PY experiments/avg_ckpt.py --ckpt-dir $D --pattern "*_iter*.pt" --last 3 --out $SWA >> $OUT/logs/swa_s$S.log 2>&1
    echo "[$(date +%H:%M:%S)] swa rc=$? -> $SWA" >> $OUT/logs/worker_$WID.log
  fi
  run_eval dtodrlswa_s${S}_iter0300_recheck dtodrlswa_s${S}_iter0300_recheck.json \
    $PY experiments/eval_dtodrl.py --checkpoint $D/dtodrl_seed${S}_iter0300.pt \
    --episodes 200 --test-seed 2000003 --output-dir $OUT/eval/dtodrl_s${S}_iter0300
  run_eval dtodrlswa_s${S}_swa3 dtodrlswa_s${S}_swa3.json \
    $PY experiments/eval_dtodrl.py --checkpoint $SWA \
    --episodes 200 --test-seed 2000003 --output-dir $OUT/eval/dtodrl_s${S}_swa3
  CK=outputs/armT_score128x3_seed$S/ckpt/gat_ppo_learned_ia_psc_seed${S}_pt/swa3_iter0300.pt
  for N in 10 20 40; do
    run_eval sc2_app${N}_armT_s${S} sc2_app${N}_armT_s${S}.json \
      $PY experiments/evaluate_paper.py --method full --checkpoint $CK --config configs/scaleapp${N}.yaml \
      --episodes 200 --test-seed 2000003 --output-dir $OUT/eval/app${N}_armT_s${S}
    run_eval sc2_app${N}_dtodrl_s${S} sc2_app${N}_dtodrl_s${S}.json \
      $PY experiments/eval_dtodrl.py --checkpoint $D/dtodrl_seed${S}_iter0300.pt --config configs/scaleapp${N}.yaml \
      --episodes 200 --test-seed 2000003 --output-dir $OUT/eval/app${N}_dtodrl_s${S}
  done
  echo "[$(date +%H:%M:%S)] WORKER $WID SEED $S ALL DONE" >> $OUT/logs/worker_$WID.log
}

if [ "$1" = "worker" ]; then worker $2 $3; exit 0; fi

# launch: seeds 0-2 on GPU 0, seeds 3-4 on GPU 1, one process per seed
for S in 0 1 2; do
  CUDA_VISIBLE_DEVICES=0 nohup setsid bash scripts/run_swa_scale2.sh worker $S $S >/dev/null 2>&1 &
  disown; sleep 3
done
for S in 3 4; do
  CUDA_VISIBLE_DEVICES=1 nohup setsid bash scripts/run_swa_scale2.sh worker $S $S >/dev/null 2>&1 &
  disown; sleep 3
done
sleep 2
ps -eo pid,etime,args | grep "run_swa_scale2.sh worker" | grep -v grep | cut -c1-120
