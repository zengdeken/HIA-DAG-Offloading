"""GAT encoder shape tests (run only when torch is installed, e.g. on the
cloud server). Validates output dimensionality, the empty-edge fast path, and
that the encoder is agnostic to the number of edge servers M (the property the
pointer action head relies on for cross-M generalization).
"""
import numpy as np
import torch

from envs.featurizer import Featurizer, F_NODE, F_EDGE
from envs.mec_dag_env import MecDagEnv
from models.edge_aware_gat import EdgeAwareGAT
from utils.config_loader import load_config

CFG = load_config("configs/small.yaml")
HIDDEN, HEADS = 64, 4


def _obs(seed=0, m=None):
    cfg = load_config("configs/small.yaml")
    if m is not None:
        cfg["env"]["n_edges"] = m
    env = MecDagEnv(cfg, seed=seed)
    env.reset()
    return Featurizer(cfg)(env)


def _to_t(obs):
    return (torch.as_tensor(obs.node_feat),
            torch.as_tensor(obs.edge_index),
            torch.as_tensor(obs.edge_feat))


def test_gat_output_shape():
    obs = _obs()
    gat = EdgeAwareGAT(F_NODE, F_EDGE, ctx_dim=HIDDEN, hidden=HIDDEN, heads=HEADS)
    nf, ei, ef = _to_t(obs)
    ctx = torch.zeros(HIDDEN)
    h = gat(nf, ei, ef, ctx)
    assert h.shape == (obs.node_feat.shape[0], HIDDEN)
    assert torch.isfinite(h).all()


def test_gat_empty_edge_fast_path():
    obs = _obs()
    gat = EdgeAwareGAT(F_NODE, F_EDGE, ctx_dim=HIDDEN, hidden=HIDDEN, heads=HEADS)
    nf = torch.as_tensor(obs.node_feat)
    ei = torch.zeros((2, 0), dtype=torch.int64)
    ef = torch.zeros((0, F_EDGE), dtype=torch.float32)
    h = gat(nf, ei, ef, torch.zeros(HIDDEN))
    assert h.shape == (obs.node_feat.shape[0], HIDDEN)
    assert torch.isfinite(h).all()


def test_gat_invariant_to_M():
    """Encoder shape depends on node/edge counts, not on the server count M."""
    gat = EdgeAwareGAT(F_NODE, F_EDGE, ctx_dim=HIDDEN, hidden=HIDDEN, heads=HEADS)
    for m in (3, 5, 8):
        obs = _obs(seed=1, m=m)
        nf, ei, ef = _to_t(obs)
        h = gat(nf, ei, ef, torch.zeros(HIDDEN))
        assert h.shape[1] == HIDDEN
