#!/bin/bash
set -u
cd /root/autodl-tmp/phase4-revised
PY=/root/autodl-tmp/HGA/bin/python
mkdir -p outputs/trace outputs/dumps outputs/paper_eval outputs/dump_jobs
LOG=outputs/dump_jobs/job_20261223.log
{
echo "START $(date)"
echo "=== trace armY1 ==="
$PY -X utf8 trace_baselines_y1.py --methods ours --seed 0 --out outputs/trace/trace_y1_seed0.json
echo "=== nopsc dumps ==="
for s in 0 1 2 3 4; do
  DSH_COST_DUMP=outputs/dumps/armY1nopsc_s${s}.json $PY -X utf8 experiments/evaluate_paper.py \
    --method learned_ia \
    --checkpoint outputs/armY1nopsc_seed${s}/ckpt/gat_ppo_learned_ia_seed${s}_pt/gat_ppo_learned_ia_seed${s}_pt_iter0300.pt \
    --episodes 200 --test-seed 2000003 --device auto \
    --output-dir outputs/paper_eval/dump_armY1nopsc_seed${s}
done
echo "=== e1 dumps ==="
for s in 0 1 2 3 4; do
  DSH_COST_DUMP=outputs/dumps/armY1e1_s${s}.json $PY -X utf8 experiments/evaluate_paper.py \
    --method full \
    --checkpoint outputs/armY1e1_seed${s}/ckpt/gat_ppo_learned_ia_psc_seed${s}_pt/gat_ppo_learned_ia_psc_seed${s}_pt_iter0300.pt \
    --episodes 200 --test-seed 2000003 --device auto \
    --output-dir outputs/paper_eval/dump_armY1e1_seed${s}
done
echo "END $(date)"
echo "ALL_DONE"
} > "$LOG" 2>&1
