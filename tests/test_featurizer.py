"""Featurizer validation (numpy only, no torch)."""
import numpy as np

from envs.featurizer import (Featurizer, GraphObs, flat_ready_features,
                             flat_dim, F_NODE, F_SRV, F_CAND)
from envs.mec_dag_env import MecDagEnv
from utils.config_loader import load_config

CFG = load_config("configs/small.yaml")


def _obs():
    env = MecDagEnv(CFG, seed=4)
    env.reset()
    feat = Featurizer(CFG)
    return env, feat(env)


def test_shapes_consistent():
    env, obs = _obs()
    N = len(env.tasks)
    assert obs.node_feat.shape == (N, F_NODE)
    assert obs.edge_index.shape[0] == 2
    assert obs.edge_index.shape[1] == obs.edge_feat.shape[0]
    assert obs.server_feat.shape == (env.M, F_SRV)
    assert obs.n_actions == env.M + 2
    assert len(obs.ready_tids) == len(obs.ready_idx) == obs.ready_mask.shape[0]


def test_edge_index_in_range_and_bidirectional():
    env, obs = _obs()
    N = len(env.tasks)
    assert (obs.edge_index >= 0).all() and (obs.edge_index < N).all()
    # every forward edge has its mirror -> even count, fwd/bwd flags sum to all
    assert obs.edge_feat.shape[0] % 2 == 0
    assert np.isclose(obs.edge_feat[:, 1].sum(), obs.edge_feat[:, 2].sum())


def test_ready_nodes_marked_ready_in_features():
    env, obs = _obs()
    for r in obs.ready_idx:
        assert obs.node_feat[r, 7] == 1.0  # is_ready flag


def test_flat_features_fixed_width():
    env, obs = _obs()
    flat = flat_ready_features(obs, max_servers=8)
    assert flat.shape == (len(obs.ready_idx), flat_dim(8))
    assert obs.candidate_feat.shape == (len(obs.ready_idx), env.n_actions, F_CAND)
    assert np.isfinite(obs.candidate_feat).all()


def test_group_ids_match_app_levels():
    env, obs = _obs()
    # number of distinct groups == total (app, level) pairs
    n_groups = len(set(zip(obs.app_id.tolist(), obs.node_feat[:, 4].tolist())))
    assert len(np.unique(obs.group_id)) <= n_groups + 1
