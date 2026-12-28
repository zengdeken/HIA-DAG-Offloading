# HIA-DAG-Offloading

Code for the paper:

**Feasibility-by-Construction Hierarchical Intention–Arbitration for Multi-Application DAG Task Offloading in Mobile Edge Computing**

HIA (Hierarchical Intention–Arbitration) is a deep-reinforcement-learning scheduler
for multi-application DAG task offloading in mobile edge computing. At every
decision epoch the ready set of tasks is placed jointly on the user devices, on
$M$ heterogeneous edge servers with admission capacities, or in the cloud:

* **Intention** — a shared edge-aware GAT policy emits one offloading intention
  per ready task through a pointer-style action head (locations are scored by
  pair, so one trained model loads across server counts);
* **Arbitration** — a learned coordinator then arbitrates the whole ready set
  sequentially under the remaining admission capacities, fusing the actor prior
  with a residual scorer through a confidence-calibrated gate, so the joint
  action is feasible **by construction**;
* **Shaping** — a regression-trained potential network supplies a dense
  potential-based SMDP shaping signal during training (training-time only; zero
  inference cost).

## Repository layout

```
algorithms/        PPO / SMDP-GAE / shaping trainer, rollout buffer
baselines/         list-scheduling rules + strong learned baselines (DTODRL, S2S-DRL, HGAT-PPO)
coordinators/      learned sequential arbitration coordinator
models/            GAT encoder, pointer head, actor-critic, potential network
shaping/           potential-based shaping helpers
envs/              MEC-DAG environment, DAG generator, featurizer, reward model, ...
  ali_v2018_library.json         380 job DAG structures (Alibaba Cluster Trace v2018)
  ali_v2018_library_train.json   300-job training subset (preregistered split)
  ali_v2018_library_test.json    80-job held-out subset
experiments/       entry points: train_*.py, evaluate_*.py, pretrain_encoder.py, ...
configs/           all experiment configurations (entry configs listed below)
scripts/           driver scripts used for the paper experiments
tests/             unit tests (python tests/run_tests.py)
utils/             config loader, metrics, seeding, logging
S2S_DRL_MEC_overlay_v2/   S2S-DRL baseline overlay sources
ali_split_library.py      builds the 300/80 job-level split (seed 20261223)
```

## Requirements

* Python 3.9 (tested with 3.9.25)
* PyTorch 2.8.0, NumPy 2.0.2, PyYAML 6.0.3 (CPU is sufficient; CUDA optional)
* `pytest` optional (for the test suite); `matplotlib` only for `paper_figures_all.py`

```bash
pip install -r requirements.txt
python tests/run_tests.py        # optional sanity check
```

## Benchmarks and data

Two benchmark families are used in the paper:

1. **Held-out real-workload benchmark.** 380 job DAG structures were extracted
   from the batch workload of the Alibaba Cluster Trace v2018 (`batch_task.csv`)
   and frozen into a preregistered job-level split of 300 training and 80
   held-out structures (split seed 20261223; stratified by node-count and
   maximum-ready-width; disjoint by job id). The library files are included in
   `envs/`; the split can be rebuilt with `python ali_split_library.py`.
   Because the trace does not record inter-task data volumes, per-task transfer
   sizes are sampled from the benchmark's established size distribution.
2. **Controlled synthetic stress benchmark.** Diamond DAGs of 12–16 tasks
   (`topology_mix: [diamond]`) and the synthetic family suite
   (`chain`, `fft`, `gauss`, `montage`, `epigenomics`).

The environment is instantiated with $K=4$ concurrent applications, $M=3$ edge
servers and one cloud tier unless a sweep changes `env.n_apps` / `env.n_edges`.

## Frozen evaluation protocol

* 200 scenarios, test seed `2000003` (scenario `e` is seeded `2000003 + 10^4 * e`,
  so every method schedules the same scenario sequence);
* greedy decoding; final checkpoint of each of 5 training seeds (0–4);
* training stream pinned with `--env-seed 3000001`; 300 iterations × 16 rollout
  episodes; cost weights α=1.0, β=0.35, λ=1.0, η=0.40, ϑ_c=0.25.

## Reproducing the main results

```bash
# 1) (once) pretrain the GAT encoder on 200 synthetic diamond graphs (no trace data)
python experiments/pretrain_encoder.py --config configs/conflict_stress_cost_full_v3.yaml \
    --seed 0 --graphs 200 --epochs 50 --out outputs/armF_pt_h64_seed0/encoder.pt

# 2) train HIA on the 300-job training subset (main configuration, armY1)
python experiments/train_psc.py --config configs/conflict_stress_cost_armY1_ali_split.yaml \
    --algo gat_ppo --coordinator learned \
    --seed 0 --env-seed 3000001 --iters 300 --device cpu \
    --pretrained-encoder outputs/armF_pt_h64_seed0/encoder.pt \
    --log-dir outputs/ali_split_armY1_seed0/logs --checkpoint-dir outputs/ali_split_armY1_seed0/ckpt

# 3) evaluate on the 80-job held-out subset (200 scenarios, frozen test seed, greedy)
python experiments/evaluate_paper.py --method full \
    --checkpoint outputs/ali_split_armY1_seed0/ckpt/gat_ppo_learned_ia_psc_seed0_pt/gat_ppo_learned_ia_psc_seed0_pt_iter0300.pt \
    --config configs/gen_ali_v2018_test.yaml --episodes 200 --test-seed 2000003 \
    --output-dir outputs/server_eval_20261222/ali_split/a4_armY1ali_split_raw_seed0
```

Repeat for `--seed 0 1 2 3 4` (each seed has its own pretrained encoder
`outputs/armF_pt_h64_seed{s}/encoder.pt`). The paper reports the mean ± SD over
the 5 seeds (HIA: 1.3498 ± 0.0366 vs DTODRL 1.4375 ± 0.0393 on the held-out
benchmark, −6.1%, paired t = −3.41).

### Baselines

All learned baselines are trained on the same 300-job training subset with the
same budget (300 iterations × 16 rollout episodes, 5 seeds), and evaluated with
the same `configs/gen_ali_v2018_test.yaml` / `--episodes 200 --test-seed 2000003`.

| Method | Training | Evaluation |
|---|---|---|
| DTODRL | `python experiments/train_dtodrl.py --config configs/dtodrl_ali_split.yaml --seed 0 --iters 300 --device cpu --output-root outputs/ali_split_dtodrl_seed0` | `python experiments/eval_dtodrl.py --checkpoint <ckpt> --config configs/gen_ali_v2018_test.yaml --episodes 200 --test-seed 2000003 --output-dir <out>` |
| S2S-DRL | `python experiments/train_strong_baseline.py --baseline s2s_drl --config configs/conflict_stress_cost_ali_split.yaml --seed 0 --iters 300 --device cuda --output-root outputs/ali_split_s2s_seed0` | `python experiments/evaluate_strong_baseline.py --baseline s2s_drl --checkpoint <ckpt> --config configs/gen_ali_v2018_test.yaml --episodes 200 --test-seed 2000003 --output-dir <out>` |
| HGAT-PPO | `python experiments/train_hgat_ppo.py --config configs/conflict_stress_cost_ali_split.yaml --seed 0 --iters 300 --device cuda --log-dir <logs> --checkpoint-dir <ckpt>` | `python experiments/evaluate_hgat_ppo.py --checkpoint <ckpt> --config configs/gen_ali_v2018_test.yaml --episodes 200 --test-seed 2000003 --out <out>` |
| MAPPO | `python experiments/train.py --algo mappo --config configs/conflict_stress_cost_ali_split.yaml --seed 0 --iters 300 --rollout-episodes 16 --eval-every 25 --eval-episodes 20 --checkpoint-every 25 --device cuda --log-dir <logs> --checkpoint-dir <ckpt>` | `python experiments/evaluate_flat_paper.py --algo mappo --checkpoint <ckpt> --config configs/gen_ali_v2018_test.yaml --episodes 200 --test-seed 2000003 --output-dir <out>` |
| MARLM-SR | `python experiments/train_psc.py --config configs/conflict_stress_cost_marlmsr_ali_split.yaml --algo gat_ppo --coordinator none --seed 0 --env-seed 3000001 --iters 300 --device cuda --log-dir <logs> --checkpoint-dir <ckpt>` | `python experiments/evaluate_paper.py --method gat --checkpoint <ckpt> --config configs/gen_ali_v2018_test.yaml --episodes 200 --test-seed 2000003 --output-dir <out>` |

Deterministic rule baselines (CPOP, HEFT, PEFT, DLS, least-loaded, nearest-edge,
local-only, cloud-only):

```bash
python experiments/evaluate_rule_paper.py --config configs/gen_ali_v2018_test.yaml \
    --episodes 200 --test-seed 2000003 --output-dir outputs/server_eval_20261222/ali_split/rules_test
```

### Ablations and controls

| Experiment | How |
|---|---|
| w/o shaping (no-PSC) | same training as HIA with `--no-psc` (`configs/conflict_stress_cost_armY1_ali_split_nopsc.yaml`); evaluate with `--method learned_ia` |
| Flat decoder (E1) | train with `configs/conflict_stress_cost_armY1_ali_split_e1.yaml` (and `..._e1_a8.yaml` for 8 applications); evaluate with `--method full` |
| 8-application scale | `configs/conflict_stress_cost_armY1_ali_split_a8.yaml` (+ `--no-psc` for the no-shaping arm) and `configs/conflict_stress_cost_armY1_ali_split_e1_a8.yaml` for E1; evaluate with `configs/gen_ali_v2018_a8.yaml` |
| No encoder warm start | main config without `--pretrained-encoder` |
| Checkpoint averaging (SWA-3) | `python experiments/avg_ckpt.py --ckpt-dir <ckpt dir> --pattern "*_iter*.pt" --last 3 --out <dir>/swa3_iter0300.pt`, then evaluate |
| Application-count scale ladder | eval configs `configs/ali_test_scaleapp{10,20,40}.yaml`, `ali_test_gen_ali_v2018_a8.yaml` |
| Server-count transfer | eval configs `configs/ali_test_gen_srv{2..8}.yaml` |
| Perturbation sweeps | `configs/ali_test_sw_{bw05,bw20,q2,q4,dl_tight,dl_loose}.yaml` |
| Cloud sweep | `configs/ali_test_cloud_sweep_p{2,4,8}_w{1,2,4}.yaml` |

Additional analysis scripts (cost decomposition dumps, weight reweighting,
trace replays for the scheduling figure, per-family dedicated training) live
in `scripts/` and at the repository root.

## Notes

* The paper's headline numbers are obtained with the main configuration
  `configs/conflict_stress_cost_armY1_ali_split.yaml` (call it the `armY1`
  configuration) and its pretrained encoder.
* Some scripts/configs are development artefacts (earlier experimental arms)
  that are not referenced in the paper; the entry points listed above are the
  paper-relevant ones.
* Server-side driver scripts contain absolute paths of the original
  environment (`/root/autodl-tmp/...`); adjust them when running elsewhere.
* Model checkpoints and full evaluation records are not included in this
  repository.

## License

MIT — see [LICENSE](LICENSE).
