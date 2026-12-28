#!/bin/bash
# Cloud sensitivity sweep launcher: 9 cells x (HIA 5 seeds + DTODRL 5 seeds) + rules.
# 6 concurrent workers (32-core cgroup quota); .ok markers make it idempotent.
ROOT=/root/autodl-tmp/phase4-revised
cd $ROOT || exit 1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=''
W=scripts/cloud_sweep_worker.sh

launch_all() {
  # one background chain per cell: hia s0-4, dtodrl s0-4, rules (sequential within chain)
  for CELL in p2_w1 p2_w2 p2_w4 p4_w1 p4_w2 p4_w4 p8_w1 p8_w2 p8_w4; do
    nohup setsid bash -c "
      for S in 0 1 2 3 4; do bash $W $CELL hia $S; done
      for S in 0 1 2 3 4; do bash $W $CELL dtodrl $S; done
      bash $W $CELL rules cloud_only
      bash $W $CELL rules heft
      bash $W $CELL rules cpop
    " > /dev/null 2>&1 &
    sleep 1
  done
  sleep 3
  echo '--- workers:' && ps -eo args | grep cloud_sweep_worker | grep -v grep | head -12
}

case ${1:-launch} in
  launch) launch_all ;;
  status) ls outputs/cloud_sweep/logs/*.ok 2>/dev/null | wc -l ;;
  *) echo 'usage: run_cloud_sweep.sh launch|status' ;;
esac
