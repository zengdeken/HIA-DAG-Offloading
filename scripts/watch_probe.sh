#!/bin/bash
# Tail slot: cheap 100-episode probes that explain the two negative/positive
# results, then a consolidated results table. No training left to start.
set -u
cd /root/autodl-tmp/phase4-revised
PY=/root/autodl-tmp/HGA/bin/python
LOG=outputs/probe_queue.log
echo "[probe] armed $(date +%T)" >> $LOG
while pgrep -f "scripts/run_armP.sh" > /dev/null; do sleep 20; done
echo "[probe] train queue free $(date +%T)" >> $LOG
D=outputs/armP_grad_envseed_seed1/ckpt/gat_ppo_learned_ia_psc_seed1_pt
for IT in 150 200 250 300; do
  CK=$(ls ${D}/*iter0${IT}.pt 2>/dev/null | head -1); [ -n "$CK" ] || continue
  $PY -u experiments/diag_order.py --checkpoint "$CK" --episodes 100 --variants default \
      --output outputs/traj_armP_s1_it${IT}.json >> $LOG 2>&1
  echo "[probe] armP s1 it$IT $(date +%T) $(grep -o '"weighted_cost": [0-9.]*' outputs/traj_armP_s1_it${IT}.json | head -1)" >> $LOG
done
E=outputs/armL_h128l3_seed0/ckpt/gat_ppo_learned_ia_psc_seed0_pt
for IT in 200 250; do
  CK=$(ls ${E}/*iter0${IT}.pt 2>/dev/null | head -1); [ -n "$CK" ] || continue
  $PY -u experiments/diag_order.py --checkpoint "$CK" --episodes 100 --variants default \
      --output outputs/traj_armL_s0_it${IT}.json >> $LOG 2>&1
  echo "[probe] armL s0 it$IT $(date +%T) $(grep -o '"weighted_cost": [0-9.]*' outputs/traj_armL_s0_it${IT}.json | head -1)" >> $LOG
done
$PY scripts/collect_results.py > outputs/RESULTS_NOW.md 2>&1
echo "[probe] DONE $(date +%T)" >> $LOG
