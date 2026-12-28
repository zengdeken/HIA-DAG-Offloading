# -*- coding: utf-8 -*-
"""PSC internal ablation variants: Layer-only beta and MLP backbone."""
import numpy as np
import torch

from utils.config_loader import load_config
from envs.mec_dag_env import MecDagEnv
from envs.featurizer import Featurizer
from models.potential import GATPotential, build_potential


def _obs():
    cfg = load_config("configs/conflict_stress_cost_stable.yaml")
    cfg["seed"] = 0
    env = MecDagEnv(cfg, seed=0)
    env.reset()
    return cfg, Featurizer(cfg)(env)


def _cfg_with(**psc_over):
    cfg = load_config("configs/conflict_stress_cost_stable.yaml")
    cfg.setdefault("psc", {}).update(psc_over)
    return cfg


def test_layeronly_beta_uniform_within_groups():
    cfg = _cfg_with(potential_uniform_beta=True)
    env = MecDagEnv(cfg, seed=0)
    env.reset()
    obs = Featurizer(cfg)(env)
    net = build_potential(cfg)
    net.eval()
    u, aux = net.contributions(obs)
    gid = torch.as_tensor(obs.group_id, dtype=torch.long)
    beta = aux["beta"].detach()
    for g in range(int(gid.max()) + 1):
        vals = beta[gid == g]
        assert (vals - vals[0]).abs().max() < 1e-6
    # per-group sums are 1 (softmax replaced by uniform)
    for g in range(int(gid.max()) + 1):
        assert abs(float(beta[gid == g].sum()) - 1.0) < 1e-5
    assert torch.isfinite(u).all()


def test_mlp_backbone_forward_and_grad():
    cfg = _cfg_with(rgd_backbone="mlp")
    net = build_potential(cfg)
    assert net.backbone == "mlp" and hasattr(net, "node_mlp")
    assert not hasattr(net, "gat")
    cfg2 = _cfg_with()
    assert build_potential(cfg2).backbone == "gat"
    _, obs = _obs()
    vals = net.trace_values([obs])
    loss = vals.sum()
    loss.backward()
    grads = [p.grad for p in net.node_mlp.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_default_variant_unchanged():
    cfg, obs = _obs()
    net = build_potential(cfg)
    assert net.backbone == "gat" and net.uniform_beta is False
    u, aux = net.contributions(obs)
    assert hasattr(net, "gat") and torch.isfinite(u).all()
