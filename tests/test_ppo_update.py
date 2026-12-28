"""PPO update / trainer smoke tests (run only when torch is installed).

Confirms that a single PPO update on a real rollout produces finite losses and
actually moves parameters, and that the trainer can complete a couple of tiny
iterations end-to-end for all three policies.
"""
import copy

import numpy as np
import torch

from algorithms.ppo import PPOConfig, ppo_update
from algorithms.rollout_buffer import RolloutBuffer
from algorithms.trainer import TrainConfig, collect_episode, train
from envs.featurizer import Featurizer
from envs.mec_dag_env import MecDagEnv
from models.policies import GraphPolicy, build_policy
from utils.config_loader import load_config

CFG = load_config("configs/small.yaml")


def _collect(policy, n_ep=3, seed=0):
    env = MecDagEnv(CFG, seed=seed)
    feat = Featurizer(CFG)
    buf = RolloutBuffer()
    for _ in range(n_ep):
        tr, _ = collect_episode(env, policy, feat)
        buf.add_episode(tr, gamma=CFG["rl"]["gamma"], lam=0.95)
    return buf


def test_ppo_update_runs_and_changes_params():
    torch.manual_seed(0)
    policy = GraphPolicy()
    buf = _collect(policy)
    assert len(buf) > 0
    before = [p.detach().clone() for p in policy.parameters()]
    opt = torch.optim.Adam(policy.parameters(), lr=3e-4)
    stats = ppo_update(policy, opt, buf, PPOConfig(update_epochs=2), "cpu")
    assert np.isfinite(stats["pg_loss"]) and np.isfinite(stats["v_loss"])
    after = [p.detach().clone() for p in policy.parameters()]
    moved = any(not torch.allclose(a, b) for a, b in zip(before, after))
    assert moved, "PPO update did not change any parameter"


def test_advantage_normalization_zero_mean():
    policy = GraphPolicy()
    buf = _collect(policy)
    buf.normalize_advantages()
    advs = np.array([r["adv_n"] for r in buf.records])
    assert abs(advs.mean()) < 1e-5
    assert abs(advs.std() - 1.0) < 0.2 or len(advs) < 3


def test_trainer_smoke_all_policies():
    for algo in ("gat_ppo", "ppo_flat", "mappo"):
        torch.manual_seed(0)
        env = MecDagEnv(CFG, seed=0)
        env.reset()
        policy = build_policy(algo, env, CFG)
        tcfg = TrainConfig(total_iters=2, rollout_episodes=2,
                           eval_every=2, eval_episodes=1, log_every=1)
        out = train(env, policy, CFG, tcfg=tcfg, device="cpu")
        assert "eval" in out and "makespan" in out["eval"]
        assert np.isfinite(out["eval"]["makespan"])
