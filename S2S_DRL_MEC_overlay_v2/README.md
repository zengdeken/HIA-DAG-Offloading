# S2S-DRL-MEC strong-baseline overlay

This package adds an adapted S2S/DRLTO baseline to the current MEC-DAG project
without modifying the existing GAT/IA/PSC implementation or existing results.

## Added files

```text
baselines/strong/s2s_drl.py
baselines/strong/__init__.py
experiments/train_strong_baseline.py
experiments/evaluate_strong_baseline.py
experiments/audit_strong_baseline.py
tests/test_s2s_drl_baseline.py
scripts/install_s2s_overlay.sh
scripts/run_s2s_smoke.sh
scripts/run_s2s_formal_300x5.sh
scripts/eval_s2s_reproduction_seed0.sh
scripts/eval_s2s_main_5x200.sh
FAIRNESS_PROTOCOL.md
REFERENCE_AUDIT.md
```

## Install safely

From the unpacked overlay directory:

```bash
bash scripts/install_s2s_overlay.sh ~/autodl-tmp/phase4-revised
```

The installer refuses to overwrite any target file that already exists.

## Stage 1: unit tests + 20-iteration smoke

```bash
cd ~/autodl-tmp/phase4-revised
bash scripts/run_s2s_smoke.sh configs/conflict_stress_cost_stable.yaml
```

The smoke script also writes `fairness_audit_seed0.json`, which records the resolved training/PPO configuration, environment/action dimensions, observation shapes, and parameter counts.

Do not start the formal 5-seed run until the smoke output is inspected for:

- finite losses and metrics;
- no state-dict/mask errors;
- non-collapsed entropy;
- plausible weighted-cost trend;
- exact completion of 20 iterations and the held-out-style evaluator.

## Stage 2: formal 300 × 5 training

```bash
bash scripts/run_s2s_formal_300x5.sh configs/conflict_stress_cost_stable.yaml
```

Outputs are isolated under:

```text
outputs/strong_baselines_v1/s2s_drl/formal300/
```

The training script refuses to overwrite an existing checkpoint directory. Use
a new `S2S_OUT_ROOT` for intentional reruns.

## Stage 3: seed0 reproduction check

After formal seed0 reaches iter300:

```bash
bash scripts/eval_s2s_reproduction_seed0.sh configs/conflict_stress_cost_stable.yaml
```

This evaluates `iter0300.pt` on validation seed `1000003` for 20 episodes. It
should be consistent with the iter300 validation record before opening the
paper held-out stream.

## Stage 4: frozen 5 × 200 held-out evaluation

```bash
bash scripts/eval_s2s_main_5x200.sh configs/conflict_stress_cost_stable.yaml
```

This uses `test-seed=2000003`, 200 scenarios, and the five independently trained
iter300 checkpoints. Each run writes per-episode JSONL plus a summary JSON.

## Architecture note

The actor uses a deterministic DAG-aware sequence order, a bidirectional LSTM
encoder, Luong-style attention, and a two-layer autoregressive decoder. The
fixed decoder vocabulary contains the current benchmark's `M+2` actions.
Action-conditional benchmark features are scored by a shared neural residual,
and the benchmark action mask is applied before sampling/greedy selection.

The critic is an event-level scalar critic because the host SMDP-PPO trainer
uses one value per decision epoch. This is an explicit benchmark adaptation;
the actor remains the S2S mechanism under comparison.
