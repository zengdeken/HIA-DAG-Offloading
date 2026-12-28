#!/bin/bash
# Runs the 25 dedicated-model trainings (5 topology families x 5 seeds, 12 in parallel on CPU)
# and, if every one of them succeeded, the evaluation of each model on its own family.
#   usage: nohup setsid -f bash scripts/run_topo_dedicated_all.sh >/dev/null 2>&1 </dev/null
# Pre-registered plan: outputs/armT_topo_PREREGISTRATION.md
cd /root/autodl-tmp/phase4-revised || exit 1
export THREADS=2
LOG=outputs/armT_topo_train.log
echo "[$(date '+%F %T')] supervisor: 25 training runs, 12 in parallel, 2 CPU threads each" >> $LOG
for f in chain fft gauss montage epigenomics; do for s in 0 1 2 3 4; do echo "$f $s"; done; done \
  | xargs -P "${NPAR:-12}" -L 1 bash scripts/run_topo_dedicated_train.sh
if [ "$(grep -c FAILED $LOG)" -eq 0 ] && [ "$(grep -c 'ALL DONE' $LOG)" -eq 25 ]; then
  echo "[$(date '+%F %T')] supervisor: all 25 training runs succeeded; launching evaluation" >> $LOG
  bash scripts/run_topo_dedicated_eval.sh launch "${NPAR:-12}" >> $LOG 2>&1
else
  echo "[$(date '+%F %T')] supervisor: evaluation NOT launched: some training run failed or did not finish" >> $LOG
fi
