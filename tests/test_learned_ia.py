"""Correctness tests for the learned stochastic IA coordinator."""
import dataclasses

import numpy as np
import torch

from algorithms.ppo import PPOConfig, ppo_update
from algorithms.rollout_buffer import RolloutBuffer
from algorithms.trainer import collect_episode
from coordinators.learned_arbitration import build_learned_coordinator
from envs.featurizer import Featurizer
from envs.mec_dag_env import MecDagEnv
from models.policies import build_policy
from utils.config_loader import load_config


def _setup(seed=0, n_edges=None):
    cfg = load_config("configs/conflict.yaml")
    cfg["seed"] = seed
    if n_edges is not None:
        cfg["env"]["n_edges"] = n_edges
    env = MecDagEnv(cfg, seed=seed)
    env.reset()
    base = build_policy("gat_ppo", env, cfg)
    coord = build_learned_coordinator(base, cfg, seed=seed)
    return env, cfg, base, coord


def test_forced_conflict_capacity_and_logprob_replay():
    """Full-v2 sequential joint arbitration: forced herd must (a) respect the
    admission capacities of every server, (b) produce stochastic decisions, and
    (c) replay to the same sequential conditional log-likelihood that was
    recorded at rollout time (the coordinator-PPO ratio methodology)."""
    torch.manual_seed(0)
    env, cfg, base, coord = _setup(seed=0)
    obs = Featurizer(cfg)(env)
    R = len(obs.ready_tids)
    assert R > 1
    # Clamp the admission slots so the forced herd necessarily overflows,
    # independent of the sampled queue occupancy.
    obs = dataclasses.replace(
        obs,
        free_slots=np.minimum(np.asarray(obs.free_slots, dtype=np.int64), 1),
        cloud_free_slots=(1 if obs.cloud_free_slots is not None else None),
    )
    # Force a herd onto edge 0 so the learned admission policy must act.
    intentions = torch.ones(R, dtype=torch.long)
    with torch.no_grad():
        executed, stats, record = coord._joint_arbitrate(
            obs, intentions, greedy=False)

    assert record.get("joint") is True
    assert record["decisions"], "forced conflict should create stochastic decisions"
    assert stats.n_overflow > 0
    # Structural capacity invariants: per-edge admissions never exceed slots.
    for m, cap in enumerate(obs.free_slots):
        assert int(np.sum(executed == m + 1)) <= int(cap)
    if obs.cloud_free_slots is not None:
        assert int(np.sum(executed == env.CLOUD)) <= int(obs.cloud_free_slots)

    # Replay consistency: the recorded old_logp (sum of per-step sampling
    # log-probs) must equal the sequential conditional log-likelihood under
    # the same parameters and the frozen behavior context.
    new_logp, entropy, n = coord.evaluate_coordinator(obs, record)
    assert n > 0 and torch.isfinite(entropy)
    assert abs(float(new_logp.detach()) - float(record["old_logp"])) < 1e-5


def test_learned_ia_prevents_environment_second_projection():
    env, cfg, _, coord = _setup(seed=3)
    feat = Featurizer(cfg)
    for _ in range(20):
        obs = feat(env)
        actions, _, _, _ = coord.step(obs)
        _, _, _, done, info = env.step(actions)
        assert info["projected_count"] == 0
        if done:
            break


def test_learned_ia_ppo_moves_score_head():
    """Coordinator PPO must consume coord_records and move score_head.

    Since the v2/v3 split, ppo_update routes parameters by optimizer group
    role ('actor' vs 'coord'), mirroring trainer.py.  A single default param
    group lands everything in the actor role and the coordinator branch never
    runs, so the optimizer here must tag the groups explicitly.
    """
    torch.manual_seed(1)
    env, cfg, _, coord = _setup(seed=1)
    feat = Featurizer(cfg)
    buf = RolloutBuffer()
    for _ in range(3):
        tr, _ = collect_episode(env, coord, feat)
        buf.add_episode(tr, cfg["rl"]["gamma"], cfg["rl"]["gae_lambda"])
    assert any(r.get("coord_record", {}).get("decisions")
               for r in buf.records if r.get("coord_record"))
    before = [p.detach().clone() for p in coord.score_head.parameters()]
    coord_ids = {id(p) for p in coord.coordinator_parameters()}
    actor_params = [p for p in coord.parameters() if id(p) not in coord_ids]
    opt = torch.optim.Adam(
        [
            {"params": actor_params, "lr": 3e-4, "role": "actor"},
            {"params": list(coord.coordinator_parameters()),
             "lr": 3e-4, "role": "coord"},
        ],
        lr=3e-4,
    )
    stats = ppo_update(coord, opt, buf, PPOConfig(update_epochs=2), "cpu")
    after = [p.detach().clone() for p in coord.score_head.parameters()]
    assert stats["n_coord_records"] > 0
    assert np.isfinite(stats["coord_pg_loss"])
    assert any(not torch.allclose(a, b) for a, b in zip(before, after))


def test_learned_ia_transfers_across_server_count():
    for M in (2, 3, 5):
        env, cfg, _, coord = _setup(seed=M, n_edges=M)
        obs = Featurizer(cfg)(env)
        scores = coord._score_matrix(obs)
        assert scores.shape == (len(obs.ready_tids), M + 2)
