"""Post-hoc block (MARLM-SR-MEC transfer) shaping: mass conservation test.

The synthetic block mass distributed over decision epochs must equal the
PBRS total |Phi(s_0)| = (1/K) sum_k q_k C_hat_k (Proposition 2), so the two
shaping modes differ only in timing and granularity.
"""
import numpy as np
import torch

from algorithms.psc import posthoc_block_terms
from envs.mec_dag_env import MecDagEnv
from envs.featurizer import Featurizer
from models.policies import build_policy
from models.potential import build_potential
from utils.config_loader import load_config


def _tiny_cfg():
    cfg = load_config("configs/conflict_stress_cost_stable.yaml")
    return cfg


def test_posthoc_block_mass_conservation():
    torch.manual_seed(0)
    cfg = _tiny_cfg()
    env = MecDagEnv(cfg, seed=0)
    env.reset()
    feat = Featurizer(cfg)
    policy = build_policy("gat_ppo", env, cfg)
    potential = build_potential(cfg)
    potential.eval()

    # Roll one episode with the plain actor.
    obs = feat(env)
    done = False
    obs_list = []
    rewards = []
    deltas = []
    while not done:
        obs = feat(env)
        actions, sampled, logp, value = policy.step(obs)
        obs_list.append(obs)
        _, r, delta, done, _ = env.step(actions)
        rewards.append(float(r))
        deltas.append(float(delta))

    terms = posthoc_block_terms(type("T", (), {"obs": obs_list})(), potential)

    # Conservation: sum of block terms == (1/K) sum_k q_k * C_hat_k.
    with torch.no_grad():
        _, aux = potential.contributions(obs_list[0])
        expected = float((aux["q"] * aux["c_hat"]).sum().item()) / max(
            float(aux["q"].numel()), 1.0)

    assert np.isfinite(terms).all()
    assert abs(sum(terms) - expected) < 1e-4, (sum(terms), expected)
    # Every task is decided exactly once, so every share lands in some epoch.
    total_decided = sum(len(o.ready_idx) for o in obs_list)
    n_nodes = obs_list[0].node_feat.shape[0]
    assert total_decided == n_nodes
