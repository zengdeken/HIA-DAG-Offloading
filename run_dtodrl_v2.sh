#!/usr/bin/env bash
# Corrected DTODRL v2: Table II hyperparameters + fixed node-head indexing.
# Two reward variants (cost / eft), 5 seeds each, 4 concurrent workers.
set -uo pipefail
CONFIG="${1:-configs/conflict_stress_cost_stable.yaml}"
ROOT="${DTODRL_V2_ROOT:-outputs/strong_baselines_v2/dtodrl}"
PY=/root/autodl-tmp/HGA/bin/python
mkdir -p "${ROOT}"

run_one() {
  local reward="$1" seed="$2"
  local tag=""; [[ "${reward}" == "eft" ]] && tag="_eftreward"
  local out="${ROOT}/${reward}/seed${seed}"
  if [[ -f "${out}/final_summary.json" ]]; then
    echo "[skip] ${reward} seed${seed} already done"; return 0
  fi
  ${PY} experiments/train_dtodrl.py \
    --config "${CONFIG}" --seed "${seed}" --iters 300 \
    --rollout-episodes 16 --eval-every 10 --eval-episodes 20 \
    --checkpoint-every 25 --pretrain-graphs 200 --pretrain-epochs 50 \
    --reward "${reward}" --device cuda \
    --output-root "${ROOT}/${reward}" \
    >> "${ROOT}/${reward}_seed${seed}.log" 2>&1
  echo "[done] ${reward} seed${seed} exit=$?"
}

export -f run_one
export CONFIG ROOT PY

# cost variants first (comparable to the main table), then eft variants.
for reward in cost eft; do
  mkdir -p "${ROOT}/${reward}"
  for seed in 0 1 2 3 4; do
    while (( $(jobs -rp | wc -l) >= 4 )); do wait -n; done
    bash -c "run_one ${reward} ${seed}" &
  done
  wait
done
echo "ALL V2 RUNS DONE"
