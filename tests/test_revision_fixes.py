"""Regression tests for the convergence/model-calibration revision."""
import copy

import numpy as np
import torch

from algorithms.ppo import PPOConfig
from envs.featurizer import Featurizer
from envs.mec_dag_env import MecDagEnv
from envs.server_model import CloudServer
from models.potential import build_potential
from utils.config_loader import load_config


def test_cloud_has_finite_parallel_slots_and_queueing():
    cloud = CloudServer(f=10.0, wan_bw=2.0, backhaul=1.0,
                        parallelism=2, queue_limit=4)
    s1, f1 = cloud.schedule(0.0, 1.0)
    s2, f2 = cloud.schedule(0.0, 1.0)
    s3, f3 = cloud.schedule(0.0, 1.0)
    assert (s1, s2) == (0.0, 0.0)
    assert s3 >= 1.0
    assert cloud.queue_len(0.0) == 3


def test_environment_capacity_projection_applies_to_bare_policy():
    cfg = load_config("configs/small.yaml")
    cfg = copy.deepcopy(cfg)
    cfg["servers"]["queue_limit"] = 1
    env = MecDagEnv(cfg, seed=17)
    env.reset()
    ready = env.get_ready_tasks()
    # Force every task to the same edge; the environment must project overflow.
    _, _, _, _, info = env.step({tid: 1 for tid in ready})
    executed = list(info["executed_actions"].values())
    assert sum(a == 1 for a in executed) <= 1
    assert info["projected_count"] >= max(0, len(ready) - 1)
    # The environment safety layer is deliberately neutral: overflow goes local
    # instead of receiving a hidden critical-path / estimated-cost coordinator.
    assert sum(a == 0 for a in executed) >= max(0, len(ready) - 1)


def test_structured_potential_is_negative_remaining_and_terminal_zero():
    cfg = load_config("configs/small.yaml")
    env = MecDagEnv(cfg, seed=5)
    env.reset()
    feat = Featurizer(cfg)
    obs0 = feat(env)
    pot = build_potential(cfg)
    u, aux = pot.contributions(obs0)
    assert torch.all(u >= 0)
    # Training rewards are -C_k/K, so each application contributes
    # (q_k * C_hat_k) / K to the magnitude of the negative potential.
    app_ids = torch.as_tensor(obs0.app_id)
    n_apps = len(aux["q"])
    for k in range(n_apps):
        got = u[app_ids == k].sum()
        want = aux["q"][k] * aux["c_hat"][k] / n_apps
        assert torch.allclose(got, want, atol=1e-5)
    phi0 = pot(obs0)
    assert float(phi0.detach()) <= 0.0
    obs_terminal = copy.deepcopy(obs0)
    obs_terminal.node_feat[:, 6:10] = 0.0
    obs_terminal.node_feat[:, 9] = 1.0
    vals = pot.trace_values([obs0, obs_terminal])
    assert abs(float(vals[-1].detach())) < 1e-6


def test_ppo_config_is_loaded_from_yaml():
    cfg = load_config("configs/default.yaml")
    p = PPOConfig.from_cfg(cfg)
    assert abs(p.lr - cfg["rl"]["ppo"]["lr"]) < 1e-12
    assert p.minibatch_epochs == cfg["rl"]["ppo"]["minibatch_epochs"]
