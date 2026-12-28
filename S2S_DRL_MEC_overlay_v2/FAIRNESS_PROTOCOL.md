# S2S-DRL-MEC Fairness Protocol

## Purpose

This overlay adapts the sequence-to-sequence DRLTO/S2S baseline to the **same**
MEC-DAG benchmark used by the proposed method. The comparison is intended to
isolate algorithmic differences rather than simulator differences.

## Frozen quantities shared with the main experiment

The formal run must use the same:

- `configs/conflict_stress_cost_stable.yaml` environment and reward;
- DAG generator and application arrival process;
- local / edge / cloud resource model;
- action feasibility mask and environment safety projection;
- SMDP transition timing, discounting, and GAE implementation;
- PPO objective and optimizer hyperparameters from the frozen config;
- training seeds `0,1,2,3,4`;
- training budget: `300 iterations × 16 rollout episodes`;
- validation cadence: every 10 iterations, 20 episodes;
- checkpoint rule for the main table: **iter0300**, not post-hoc best checkpoint;
- held-out evaluation stream: `test-seed=2000003`, 200 scenarios;
- metrics and lower-is-better interpretation used by the main paper table.

## Quantities that remain method-specific

Fairness does **not** require forcing all methods to have the same network
architecture. The S2S baseline retains:

- recurrent sequence encoder;
- bidirectional encoding;
- Luong-style attention;
- autoregressive recurrent decoder;
- 256 recurrent units;
- two decoder layers;
- zero dropout.

These are part of the baseline definition. The host PPO learning rate, clipping,
entropy schedule, GAE, and interaction budget are shared by default.

## Observation fairness

The baseline is not given a reduced state. It consumes the host `GraphObs` and
uses:

- node/task features;
- DAG dependency summaries derived from the same edge representation;
- global state;
- edge-server aggregate state;
- cloud state through the benchmark candidate features;
- action-conditional latency/queue/execution/energy/occupancy features;
- exactly the same per-task action mask.

The representation differs (sequence + recurrent attention rather than graph
message passing), but the available information set is not intentionally
weakened.

## Action-space adaptation

The original public DRLTO implementation uses a binary local/MEC action. For the
unified benchmark, the S2S decoder vocabulary is adapted to the benchmark's
fixed action set:

`0=local, 1..M=edge servers, M+1=cloud`.

This is necessary for problem equivalence. It also means the S2S baseline has a
fixed output vocabulary for the training value of `M`; it should not be
presented as zero-shot server-cardinality transferable.

## Hyperparameter tuning rule

Do not tune on the final held-out stream. If the default baseline fails to learn
for a clearly optimization-related reason, define a small validation-only grid
**before** inspecting held-out results, record every trial, and grant comparable
tuning budget to other learned strong baselines.

## Statistical rule

The primary replication unit is the independently trained policy seed (`n=5`).
The 200 held-out scenarios are paired across methods and are useful for
distribution plots and paired scenario diagnostics, but they must not be treated
as 1000 independent training replicates.
