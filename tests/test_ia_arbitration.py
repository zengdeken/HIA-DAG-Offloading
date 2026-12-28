"""Framework-free tests for the intention-arbitration core (no torch needed).

These validate the Phase-3 correctness guarantees directly on the pure
`arbitrate` function: capacity invariant K_m, feasibility, no-conflict identity,
overflow rerouting, and epsilon behaviour.
"""
import numpy as np

from coordinators.arbitration import arbitrate, is_edge


def _mask_all(R, A):
    return np.ones((R, A), dtype=bool)


def test_no_conflict_is_identity():
    # M=2, plenty of capacity; intentions fit -> executed == intended
    M = 2
    free = np.array([3, 3])
    intended = np.array([1, 2, 0, 3, 1])   # edge0, edge1, local, cloud, edge0
    logits = np.zeros((5, M + 2))
    ex, st = arbitrate(intended, logits, _mask_all(5, M + 2), free, epsilon=0.0)
    assert np.array_equal(ex, intended)
    assert st.n_overflow == 0


def test_capacity_invariant_under_herd():
    # all five tasks pile onto edge0 (action 1); capacity is 2
    M = 2
    free = np.array([2, 2])
    R = 5
    intended = np.array([1, 1, 1, 1, 1])
    logits = np.zeros((R, M + 2))
    logits[:, 2] = 1.0       # edge1 is the preferred fallback
    urgency = np.array([5, 4, 3, 2, 1], dtype=float)
    ex, st = arbitrate(intended, logits, _mask_all(R, M + 2), free,
                       urgency=urgency, epsilon=0.0)
    # capacity respected on every edge
    for m in range(M):
        assert int((ex == m + 1).sum()) <= free[m]
    # exactly 2 admitted to the intended edge0, 3 overflow
    assert st.n_overflow == 3
    # highest-urgency tasks keep their intended edge0
    assert ex[0] == 1 and ex[1] == 1


def test_overflow_reroutes_to_cloud_when_edges_full():
    # one edge, capacity 1, three tasks want it; cloud is the only spare target
    M = 1
    free = np.array([1])
    R = 3
    intended = np.array([1, 1, 1])
    mask = _mask_all(R, M + 2)
    logits = np.zeros((R, M + 2))
    logits[:, M + 1] = 2.0   # cloud preferred over local for the overflow
    ex, st = arbitrate(intended, logits, mask, free,
                       urgency=np.array([3., 2., 1.]), epsilon=0.0)
    assert int((ex == 1).sum()) == 1
    assert st.n_overflow == 2
    # the two overflow tasks go to cloud (action M+1)
    assert int((ex == M + 1).sum()) == 2


def test_feasibility_respected():
    # mask out cloud for everyone; overflow must fall back to local, not cloud
    M = 1
    free = np.array([1])
    R = 3
    intended = np.array([1, 1, 1])
    mask = _mask_all(R, M + 2)
    mask[:, M + 1] = False          # cloud infeasible
    logits = np.zeros((R, M + 2))
    logits[:, M + 1] = 5.0          # would prefer cloud, but it's masked
    ex, st = arbitrate(intended, logits, mask, free,
                       urgency=np.array([3., 2., 1.]), epsilon=0.0)
    for i in range(R):
        assert bool(mask[i, ex[i]]), "executed action must be feasible"
    assert int((ex == 0).sum()) == 2     # rerouted to local


def test_epsilon_one_still_respects_capacity_and_feasibility():
    M = 3
    free = np.array([2, 1, 0])
    R = 7
    rng = np.random.default_rng(0)
    intended = rng.integers(1, M + 1, size=R)   # all want some edge
    mask = _mask_all(R, M + 2)
    logits = rng.normal(size=(R, M + 2))
    ex, st = arbitrate(intended, logits, mask, free,
                       urgency=rng.normal(size=R), epsilon=1.0, rng=rng)
    for m in range(M):
        assert int((ex == m + 1).sum()) <= free[m]
    for i in range(R):
        assert bool(mask[i, ex[i]])


def test_deterministic_at_epsilon_zero():
    M = 2
    free = np.array([1, 1])
    R = 4
    intended = np.array([1, 1, 2, 2])
    logits = np.arange(R * (M + 2), dtype=float).reshape(R, M + 2)
    urg = np.array([1., 2., 3., 4.])
    a, _ = arbitrate(intended, logits, _mask_all(R, M + 2), free,
                     urgency=urg, epsilon=0.0)
    b, _ = arbitrate(intended, logits, _mask_all(R, M + 2), free,
                     urgency=urg, epsilon=0.0)
    assert np.array_equal(a, b)


def test_invariants_hold_on_real_env_obs():
    """Pull a real GraphObs (real masks + free_slots) and force a herd:
    every ready task intends edge 0. Capacity + feasibility must still hold."""
    from utils.config_loader import load_config
    from envs.mec_dag_env import MecDagEnv
    from envs.featurizer import Featurizer

    cfg = load_config("configs/conflict.yaml")
    env = MecDagEnv(cfg, seed=0)
    env.reset()
    obs = Featurizer(cfg)(env)
    R = len(obs.ready_tids)
    M = obs.server_feat.shape[0]
    assert R > 0
    intended = np.ones(R, dtype=int)            # everyone -> edge 0 (herd)
    logits = np.zeros((R, M + 2))
    ex, st = arbitrate(intended, logits, obs.ready_mask, obs.free_slots,
                       epsilon=0.0)
    for m in range(M):
        assert int((ex == m + 1).sum()) <= int(obs.free_slots[m])
    for i in range(R):
        assert bool(obs.ready_mask[i, ex[i]])


def test_finite_cloud_capacity_is_respected():
    M = 2
    R = 5
    cloud = M + 1
    intended = np.full(R, cloud, dtype=int)
    logits = np.zeros((R, M + 2), dtype=float)
    logits[:, 1] = 1.0
    ex, st = arbitrate(
        intended, logits, _mask_all(R, M + 2), np.array([2, 2]),
        urgency=np.arange(R, dtype=float), epsilon=0.0, cloud_slots=1,
    )
    assert int((ex == cloud).sum()) <= 1
    assert st.cloud_admitted <= 1
    for m in range(M):
        assert int((ex == m + 1).sum()) <= 2
