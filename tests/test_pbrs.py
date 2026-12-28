"""Framework-free tests for Phase-4 PBRS guarantees (no torch needed).

Validates the three theoretical claims directly on the numpy shaping core and
against the SMDP-GAE implementation.  The training path intentionally does not
force the converged shaped-value identity during early learning:
  * Theorem 1   policy invariance  (return offset by -coef*Phi_0)
  * Proposition 2 boundedness      (telescoping shaping sum == -Phi_0)
  * Proposition 3 GAE consistency  (advantages invariant; targets shift by -Phi)
"""
import numpy as np

from algorithms.gae import smdp_gae, discounted_return
from shaping.pbrs import (shaping_terms, shaped_rewards,
                          time_discounted_shaping_sum, shaped_return)

GAMMA, LAM = 0.99, 0.95


def _traj(seed, N=12):
    rng = np.random.default_rng(seed)
    rewards = rng.uniform(0.0, 1.0, size=N)
    deltas = rng.uniform(0.05, 2.0, size=N)        # unequal sojourn times
    values = rng.normal(0.0, 1.0, size=N)
    phis = rng.normal(0.0, 1.0, size=N)            # arbitrary potential
    return rewards, deltas, values, phis


# ---- Proposition 2: boundedness / telescoping -----------------------------
def test_telescoping_sum_equals_neg_phi0():
    for seed in range(5):
        _, deltas, _, phis = _traj(seed)
        s = time_discounted_shaping_sum(deltas, phis, GAMMA, terminal_phi=0.0)
        assert abs(s - (-phis[0])) < 1e-9


def test_telescoping_with_nonzero_terminal():
    _, deltas, _, phis = _traj(7)
    term = 0.37
    s = time_discounted_shaping_sum(deltas, phis, GAMMA, terminal_phi=term)
    t_N = float(np.sum(deltas))
    assert abs(s - (GAMMA ** t_N * term - phis[0])) < 1e-9


def test_shaping_sum_bounded_by_phi0_any_length():
    # boundedness: |sum| <= |Phi_0| exactly (== -Phi_0), independent of N/deltas
    for N in (1, 3, 30, 200):
        rng = np.random.default_rng(N)
        deltas = rng.uniform(0.01, 5.0, size=N)
        phis = rng.normal(0, 3.0, size=N)
        s = time_discounted_shaping_sum(deltas, phis, GAMMA)
        assert abs(s) <= abs(phis[0]) + 1e-9


# ---- Theorem 1: policy invariance (constant return offset) ----------------
def test_shaped_return_is_original_minus_phi0():
    for coef in (1.0, 0.5, 2.0):
        for seed in range(4):
            rewards, deltas, _, phis = _traj(seed)
            rprime = shaped_rewards(rewards, deltas, phis, GAMMA, coef=coef)
            g_orig = shaped_return(rewards, deltas, GAMMA)
            g_shaped = shaped_return(rprime, deltas, GAMMA)
            assert abs(g_shaped - (g_orig - coef * phis[0])) < 1e-9


def test_zero_potential_is_identity():
    rewards, deltas, _, _ = _traj(3)
    phis = np.zeros(len(rewards))
    rprime = shaped_rewards(rewards, deltas, phis, GAMMA)
    assert np.allclose(rprime, rewards)


# ---- Proposition 3: GAE consistency ---------------------------------------
def test_td_residuals_identical():
    """delta'_n = delta_n elementwise when V' = V - Phi."""
    rewards, deltas, values, phis = _traj(11)
    N = len(rewards)
    rprime = shaped_rewards(rewards, deltas, phis, GAMMA)
    vprime = values - phis                          # V'(s) = V(s) - Phi(s)
    for n in range(N):
        gn = GAMMA ** deltas[n]
        v_next = values[n + 1] if n + 1 < N else 0.0
        vp_next = vprime[n + 1] if n + 1 < N else 0.0
        d = rewards[n] + gn * v_next - values[n]
        dp = rprime[n] + gn * vp_next - vprime[n]
        assert abs(d - dp) < 1e-9


def test_gae_advantages_invariant_and_targets_shift():
    """smdp_gae advantages computed on (shaped reward, shaped value) equal those
    on (original reward, original value); value targets shift by -Phi."""
    for seed in range(4):
        rewards, deltas, values, phis = _traj(seed)
        rprime = shaped_rewards(rewards, deltas, phis, GAMMA)
        vprime = values - phis
        adv, ret = smdp_gae(list(rewards), list(deltas), list(values),
                            GAMMA, LAM, last_value=0.0)
        adv_p, ret_p = smdp_gae(list(rprime), list(deltas), list(vprime),
                                GAMMA, LAM, last_value=0.0)
        assert np.allclose(adv, adv_p, atol=1e-9), "advantages must be invariant"
        assert np.allclose(ret_p, ret - phis, atol=1e-9), "targets shift by -Phi"


def test_rgd_target_is_value_estimate():
    """RGD supervision target = discounted remaining return; sanity: it equals
    the lam=1 GAE return target when values are ignored (exact MC return)."""
    rewards, deltas, _, _ = _traj(5)
    G = discounted_return(rewards, deltas, GAMMA)
    # MC return with lam=1 and zero values gives adv == G, ret == G
    adv, ret = smdp_gae(list(rewards), list(deltas),
                        [0.0] * len(rewards), GAMMA, lam=1.0, last_value=0.0)
    assert np.allclose(adv, G, atol=1e-9)


# ---- buffer wiring (torch-free part of algorithms.psc) --------------------
def test_add_shaped_episode_wiring():
    """add_shaped_episode shapes rewards, runs smdp_gae, and copies obs/action
    /logp across without reordering. Uses stub trace + stub buffer (no torch)."""
    from types import SimpleNamespace
    from algorithms.psc import add_shaped_episode
    rewards, deltas, values, phis = _traj(2, N=10)
    tr = SimpleNamespace(
        obs=[f"o{n}" for n in range(10)], actions=[f"a{n}" for n in range(10)],
        logp=[f"l{n}" for n in range(10)], values=list(values),
        rewards=list(rewards), deltas=list(deltas))
    buf = SimpleNamespace(records=[])
    add_shaped_episode(buf, tr, list(phis), GAMMA, LAM, coef=1.0)
    assert len(buf.records) == 10
    assert buf.records[4]["obs"] == "o4" and buf.records[4]["actions"] == "a4"
    rprime = shaped_rewards(rewards, deltas, phis, GAMMA, coef=1.0)
    adv_ref, ret_ref = smdp_gae(list(rprime), list(deltas), list(values),
                               GAMMA, LAM, 0.0)
    assert np.allclose([r["adv"] for r in buf.records], adv_ref, atol=1e-9)
    assert np.allclose([r["ret"] for r in buf.records], ret_ref, atol=1e-9)
    assert all("value_offset" not in r for r in buf.records)


def test_training_shaping_changes_early_advantages():
    """With an unshifted rollout critic, nonzero PBRS changes early GAE signal.

    This is the mechanism PSC needs for acceleration. Proposition 3 still says
    that the difference vanishes asymptotically once the critic has learned
    V_shaped = V_raw - Phi.
    """
    rewards, deltas, values, phis = _traj(17, N=10)
    rprime = shaped_rewards(rewards, deltas, phis, GAMMA, coef=0.5)
    adv_raw, _ = smdp_gae(list(rewards), list(deltas), list(values),
                          GAMMA, LAM, 0.0)
    adv_shaped, _ = smdp_gae(list(rprime), list(deltas), list(values),
                             GAMMA, LAM, 0.0)
    assert not np.allclose(adv_raw, adv_shaped, atol=1e-8)


def test_shaping_coefficient_ramps_after_warmup():
    from algorithms.psc import PSCConfig, active_shaping_coef
    cfg = PSCConfig(warmup_iters=10, shaping_ramp_iters=20, shaping_coef=0.5)
    assert active_shaping_coef(10, cfg) == 0.0
    assert abs(active_shaping_coef(20, cfg) - 0.25) < 1e-12
    assert abs(active_shaping_coef(30, cfg) - 0.5) < 1e-12
    assert abs(active_shaping_coef(100, cfg) - 0.5) < 1e-12
