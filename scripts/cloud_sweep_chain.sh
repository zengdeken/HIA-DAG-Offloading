#!/bin/bash
# Full sweep chain for ONE cell: hia 5 seeds + dtodrl 5 seeds. Rules are done.
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="" OMP_WAIT_POLICY=PASSIVE
CELL=$1
W=scripts/cloud_sweep_worker.sh
for S in 0 1 2 3 4; do bash $W $CELL hia $S; done
for S in 0 1 2 3 4; do bash $W $CELL dtodrl $S; done
echo "[$(date +%H:%M:%S)] chain $CELL ALL DONE" >> outputs/cloud_sweep/logs/worker.log
