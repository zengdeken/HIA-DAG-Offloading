"""Actor-critic / pointer-head tests (run only when torch is installed).

Covers the four correctness properties the Phase-2 design hinges on:
  1. pointer head emits [R, M+2] logits (loc | edge_1..edge_M | cloud);
  2. action masking pushes infeasible actions to ~zero probability;
  3. the SAME GraphPolicy runs with zero modification on a different M
     (variable-length action head -> cross-server-count generalization);
  4. the intention log-prob from step() equals evaluate()'s log-prob for the
     same action -> the PPO importance ratio uses the intention log-prob
     (doc 8.3) and is exactly 1 at collection time.
"""
import numpy as np
import torch

from envs.featurizer import Featurizer
from envs.mec_dag_env import MecDagEnv
from models.policies import GraphPolicy, build_policy
from utils.config_loader import load_config


def _obs(seed=0, m=None):
    cfg = load_config("configs/small.yaml")
    if m is not None:
        cfg["env"]["n_edges"] = m
    env = MecDagEnv(cfg, seed=seed)
    env.reset()
    return env, Featurizer(cfg)(env)


def test_pointer_logits_shape():
    env, obs = _obs()
    policy = GraphPolicy()
    logits, value = policy._forward(obs)
    R = len(obs.ready_tids)
    assert logits.shape == (R, env.n_actions)        # M + 2
    assert value.dim() == 0 or value.numel() == 1     # scalar epoch value


def test_action_mask_blocks_infeasible():
    env, obs = _obs()
    # forcibly mask out cloud for every ready task
    obs.ready_mask[:, -1] = False
    policy = GraphPolicy()
    logits, _ = policy._forward(obs)
    probs = torch.softmax(logits, dim=-1)
    assert torch.allclose(probs[:, -1], torch.zeros_like(probs[:, -1]),
                          atol=1e-6)


def test_variable_M_zero_modification_transfer():
    """A GraphPolicy trained-shaped at M=3 must forward unchanged at M=8."""
    policy = GraphPolicy()
    for m in (3, 5, 8):
        env, obs = _obs(seed=2, m=m)
        logits, value = policy._forward(obs)
        assert logits.shape[1] == m + 2
        assert torch.isfinite(logits).all()


def test_intention_logprob_consistency():
    """step() log-prob == evaluate() log-prob for the sampled action."""
    torch.manual_seed(0)
    env, obs = _obs(seed=3)
    policy = GraphPolicy()
    actions, a, logp, value = policy.step(obs)
    logp2, ent, value2 = policy.evaluate(obs, a)
    assert torch.allclose(logp, logp2, atol=1e-5)
    # ratio = exp(logp2 - logp) == 1 at collection time
    ratio = torch.exp(logp2 - logp)
    assert torch.allclose(ratio, torch.ones_like(ratio), atol=1e-5)


def test_flat_and_mappo_build_and_forward():
    env, obs = _obs(seed=4)
    cfg = load_config("configs/small.yaml")
    for algo in ("ppo_flat", "mappo"):
        policy = build_policy(algo, env, cfg)
        logits, value = policy._forward(obs)
        assert logits.shape == (len(obs.ready_tids), env.n_actions)
        assert torch.isfinite(logits).all()
