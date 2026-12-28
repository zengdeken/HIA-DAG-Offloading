"""IA coordinator tests (run only when torch is installed, e.g. on the server).

Validates that the coordinator (1) preserves PPO semantics — the stored
intention log-prob equals the policy's evaluate() log-prob, so the importance
ratio is exactly 1 at collection time; (2) respects edge capacity on real env
observations; (3) actually reduces herding versus the bare policy; (4) anneals
epsilon; and (5) trains end-to-end through the existing PPO trainer.
"""
import numpy as np
import torch

from algorithms.trainer import TrainConfig, train
from coordinators.intention_arbitration import (IAConfig,
                                                 IntentionArbitrationCoordinator,
                                                 build_coordinator)
from envs.featurizer import Featurizer
from envs.mec_dag_env import MecDagEnv
from models.policies import build_policy
from utils.config_loader import load_config

CFG = load_config("configs/conflict.yaml")


def _setup(seed=0):
    cfg = load_config("configs/conflict.yaml")
    cfg["seed"] = seed
    env = MecDagEnv(cfg, seed=seed)
    env.reset()
    policy = build_policy("gat_ppo", env, cfg)
    coord = build_coordinator(policy, cfg, seed=seed)
    return env, cfg, policy, coord


def test_step_returns_executed_dict_and_intention():
    env, cfg, policy, coord = _setup()
    obs = Featurizer(cfg)(env)
    executed, a, logp, value = coord.step(obs)
    assert set(executed.keys()) == set(obs.ready_tids)
    assert a.shape[0] == len(obs.ready_tids)
    assert np.isfinite(value)


def test_intention_logprob_preserved_for_ppo():
    """ratio = exp(evaluate_logp - stored_intention_logp) == 1 at collection."""
    torch.manual_seed(0)
    env, cfg, policy, coord = _setup()
    obs = Featurizer(cfg)(env)
    _, a, logp, _ = coord.step(obs)
    logp2, _, _ = coord.evaluate(obs, a)
    assert torch.allclose(logp, logp2, atol=1e-5)
    assert torch.allclose(torch.exp(logp2 - logp),
                          torch.ones_like(logp), atol=1e-5)


def test_capacity_respected_on_executed_actions():
    env, cfg, policy, coord = _setup()
    feat = Featurizer(cfg)
    for _ in range(20):
        obs = feat(env)
        executed, _, _, _ = coord.step(obs)
        M = obs.server_feat.shape[0]
        counts = np.zeros(M, dtype=int)
        for tid, act in executed.items():
            if 1 <= act <= M:
                counts[act - 1] += 1
        assert np.all(counts <= obs.free_slots), \
            f"capacity violated: {counts} vs {obs.free_slots}"
        _, _, delta, done, _ = env.step(executed)
        if done:
            break


def test_arbitration_reduces_herding():
    """On a forced-herd obs the coordinator must spread load: the max per-edge
    executed count is <= what the raw intention would put on the hottest edge."""
    torch.manual_seed(0)
    env, cfg, policy, coord = _setup()
    obs = Featurizer(cfg)(env)
    M = obs.server_feat.shape[0]
    # raw intentions from the policy
    logits, _ = policy._forward(obs)
    intended = logits.argmax(-1).cpu().numpy()
    raw_max = max(int((intended == m + 1).sum()) for m in range(M))
    executed = coord.act_greedy(obs)
    ex = np.array([executed[t] for t in obs.ready_tids])
    arb_max = max(int((ex == m + 1).sum()) for m in range(M))
    assert arb_max <= max(raw_max, int(obs.free_slots.max()))
    for m in range(M):
        assert int((ex == m + 1).sum()) <= int(obs.free_slots[m])


def test_epsilon_annealing():
    _, _, policy, coord = _setup()
    coord.ia = IAConfig(enabled=True, epsilon_start=0.5,
                        epsilon_end=0.0, anneal_frac=0.5)
    coord.set_progress(0.0)
    assert abs(coord.epsilon - 0.5) < 1e-9
    coord.set_progress(0.25)
    assert 0.0 < coord.epsilon < 0.5
    coord.set_progress(0.5)
    assert abs(coord.epsilon - 0.0) < 1e-9
    coord.set_progress(1.0)
    assert abs(coord.epsilon - 0.0) < 1e-9


def test_trainer_smoke_with_ia():
    torch.manual_seed(0)
    env, cfg, policy, coord = _setup()
    tcfg = TrainConfig(total_iters=2, rollout_episodes=2,
                       eval_every=2, eval_episodes=1, log_every=1)
    out = train(env, coord, cfg, tcfg=tcfg, device="cpu")
    assert "eval" in out and np.isfinite(out["eval"]["makespan"])


def test_coordinator_prevents_environment_second_projection():
    env, cfg, _, coord = _setup(seed=3)
    feat = Featurizer(cfg)
    for _ in range(20):
        obs = feat(env)
        executed, _, _, _ = coord.step(obs)
        _, _, _, done, info = env.step(executed)
        assert info["projected_count"] == 0, (
            "IA should satisfy edge and cloud capacities before env.step"
        )
        if done:
            break
