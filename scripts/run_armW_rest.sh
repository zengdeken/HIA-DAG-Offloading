#!/usr/bin/env bash
set -u
# gpu0 lane: wait for seed0 (train+evals) to finish, then seed2, then seed4
while ps -eo args | grep -q "armW_nopsc_seed0"; do sleep 60; done
bash scripts/run_armW.sh 2 0
bash scripts/run_armW.sh 4 0
