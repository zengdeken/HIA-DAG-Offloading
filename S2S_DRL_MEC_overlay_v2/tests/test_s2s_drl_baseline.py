import numpy as np
import torch

from baselines.strong.s2s_drl import S2SArchitecture, S2SDRLPolicy
from envs.featurizer import F_CAND, F_EDGE, F_GLB, F_NODE, F_SRV, GraphObs


def make_obs():
    # Four nodes, two edge servers => actions [local, edge0, edge1, cloud].
    n, m, a = 4, 2, 4
    node = np.zeros((n, F_NODE), np.float32)
    node[:, 3] = [1.0, 0.8, 0.6, 0.4]  # criticality
    node[:, 4] = [0.0, 0.5, 0.5, 1.0]  # depth
    node[:, 7] = 1.0
    # Forward edges 0->1, 0->2, 1->3 plus reverse message edges.
    src = [0, 1, 0, 2, 1, 3]
    dst = [1, 0, 2, 0, 3, 1]
    edge_index = np.asarray([dst, src], np.int64)
    edge_feat = np.asarray([
        [0.2, 1, 0], [0.2, 0, 1],
        [0.3, 1, 0], [0.3, 0, 1],
        [0.4, 1, 0], [0.4, 0, 1],
    ], np.float32)
    ready_idx = np.asarray([1, 2], np.int64)
    ready_mask = np.asarray([
        [1, 1, 0, 1],
        [1, 0, 1, 1],
    ], bool)
    candidate = np.random.default_rng(7).random((2, a, F_CAND), dtype=np.float32)
    return GraphObs(
        node_feat=node,
        edge_index=edge_index,
        edge_feat=edge_feat,
        group_id=np.asarray([0, 1, 1, 2], np.int64),
        app_id=np.zeros(n, np.int64),
        ready_idx=ready_idx,
        ready_tids=[11, 12],
        ready_mask=ready_mask,
        server_feat=np.random.default_rng(1).random((m, F_SRV), dtype=np.float32),
        cloud_feat=np.random.default_rng(2).random(F_SRV, dtype=np.float32),
        global_feat=np.random.default_rng(3).random(F_GLB, dtype=np.float32),
        n_actions=a,
        free_slots=np.asarray([1, 1], np.int64),
        candidate_feat=candidate,
    )


def test_step_respects_action_mask_and_evaluate_matches_logprob():
    torch.manual_seed(123)
    obs = make_obs()
    policy = S2SDRLPolicy(
        n_actions=obs.n_actions,
        arch=S2SArchitecture(hidden=32, decoder_layers=2, action_embed_dim=16),
    )
    actions, a, old_logp, value = policy.step(obs)
    assert set(actions) == set(obs.ready_tids)
    assert a.shape == old_logp.shape == (2,)
    assert np.isfinite(value)

    # Check physical mask for each decoded task by mapping dictionary output.
    for row, tid in enumerate(obs.ready_tids):
        assert obs.ready_mask[row, actions[tid]]

    new_logp, entropy, value_t = policy.evaluate(obs, a)
    torch.testing.assert_close(new_logp.detach(), old_logp, atol=1e-6, rtol=1e-6)
    assert entropy.shape == (2,)
    assert torch.isfinite(value_t)


def test_greedy_is_deterministic_and_masked():
    obs = make_obs()
    policy = S2SDRLPolicy(
        n_actions=obs.n_actions,
        arch=S2SArchitecture(hidden=32, decoder_layers=2, action_embed_dim=16),
    )
    a1 = policy.act_greedy(obs)
    a2 = policy.act_greedy(obs)
    assert a1 == a2
    for row, tid in enumerate(obs.ready_tids):
        assert obs.ready_mask[row, a1[tid]]


def test_ppo_evaluate_has_gradients():
    obs = make_obs()
    policy = S2SDRLPolicy(
        n_actions=obs.n_actions,
        arch=S2SArchitecture(hidden=32, decoder_layers=2, action_embed_dim=16),
    )
    _actions, a, _logp, _value = policy.step(obs)
    logp, entropy, value = policy.evaluate(obs, a)
    loss = -(logp.mean() + 0.01 * entropy.mean()) + 0.5 * value.square()
    loss.backward()
    grads = [p.grad for p in policy.parameters() if p.requires_grad and p.grad is not None]
    assert grads
    assert all(torch.isfinite(g).all() for g in grads)
