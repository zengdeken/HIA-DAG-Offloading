#!/usr/bin/env bash
set -euo pipefail

SRC_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DST_ROOT="${1:-}"
if [[ -z "${DST_ROOT}" ]]; then
  echo "Usage: bash scripts/install_s2s_overlay.sh /path/to/phase4-revised" >&2
  exit 2
fi
DST_ROOT="$(cd "${DST_ROOT}" && pwd)"

files=(
  "baselines/strong/__init__.py"
  "baselines/strong/s2s_drl.py"
  "experiments/train_strong_baseline.py"
  "experiments/evaluate_strong_baseline.py"
  "experiments/audit_strong_baseline.py"
  "tests/test_s2s_drl_baseline.py"
  "scripts/run_s2s_smoke.sh"
  "scripts/run_s2s_formal_300x5.sh"
  "scripts/eval_s2s_reproduction_seed0.sh"
  "scripts/eval_s2s_main_5x200.sh"
)

for rel in "${files[@]}"; do
  if [[ -e "${DST_ROOT}/${rel}" ]]; then
    echo "REFUSING TO OVERWRITE: ${DST_ROOT}/${rel}" >&2
    exit 3
  fi
done

for rel in "${files[@]}"; do
  mkdir -p "$(dirname "${DST_ROOT}/${rel}")"
  cp "${SRC_ROOT}/${rel}" "${DST_ROOT}/${rel}"
done
chmod +x "${DST_ROOT}"/scripts/run_s2s_*.sh "${DST_ROOT}"/scripts/eval_s2s_*.sh

echo "Installed S2S overlay without modifying existing files."
echo "Project: ${DST_ROOT}"
