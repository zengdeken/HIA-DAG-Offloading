#!/bin/bash
# After tonight's two training runs are done, measure the checkpoint trajectory
# of both armL seeds (100 episodes each). Answers: did the wider backbone make
# learning monotone, or does it still wander in the last 100 iterations?
set -u
cd /root/autodl-tmp/phase4-revised
PY=/root/autodl-tmp/HGA/bin/python
LOG=outputs/traj_queue.log
echo "[traj] armed $(date +%T)" >> $LOG
while pgrep -f "scripts/watch_shift.sh" > /dev/null; do sleep 30; done
echo "[traj] shift done, start $(date +%T)" >> $LOG
for S in 0 1; do
  D=outputs/armL_h128l3_seed${S}/ckpt/gat_ppo_learned_ia_psc_seed${S}_pt
  [ -d "$D" ] || continue
  for IT in 150 200 250 300; do
    CK=$(ls ${D}/*iter0${IT}.pt 2>/dev/null | head -1)
    [ -n "$CK" ] || continue
    $PY -u experiments/diag_order.py --checkpoint "$CK" --episodes 100 \
        --variants default --output outputs/traj_armL_s${S}_it${IT}.json \
        >> $LOG 2>&1
    echo "[traj] s$S it$IT done $(date +%T)" >> $LOG
  done
done
echo "[traj] DONE $(date +%T)" >> $LOG
