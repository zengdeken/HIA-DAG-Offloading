"""Pure-numpy validation of SMDP-GAE (no torch required)."""
import numpy as np

from algorithms.gae import smdp_gae, discounted_return


def test_lambda_one_equals_mc_return_minus_value():
    rng = np.random.default_rng(0)
    r = rng.uniform(0, 1, size=12).tolist()
    d = rng.uniform(0.1, 2.0, size=12).tolist()
    v = rng.uniform(-1, 1, size=12).tolist()
    adv, ret = smdp_gae(r, d, v, gamma=0.99, lam=1.0, last_value=0.0)
    mc = discounted_return(r, d, gamma=0.99)
    # With lam=1, advantage = MC_return - V(s_n); return target = MC return.
    assert np.allclose(adv, mc - np.asarray(v), atol=1e-9)
    assert np.allclose(ret, mc, atol=1e-9)


def test_lambda_zero_is_one_step_td():
    r = [1.0, 0.5, 0.2]
    d = [0.5, 1.5, 1.0]
    v = [0.3, 0.4, 0.1]
    adv, ret = smdp_gae(r, d, v, gamma=0.9, lam=0.0, last_value=0.0)
    for n in range(3):
        g = 0.9 ** d[n]
        nv = v[n + 1] if n + 1 < 3 else 0.0
        assert abs(adv[n] - (r[n] + g * nv - v[n])) < 1e-12


def test_exact_value_gives_zero_advantage():
    """If V equals the true MC value, GAE advantages are ~0 for any lambda."""
    r = [0.4, 0.6, 0.1, 0.9]
    d = [1.0, 0.5, 2.0, 0.3]
    v = discounted_return(r, d, gamma=0.95).tolist()
    for lam in (0.0, 0.5, 0.95, 1.0):
        adv, _ = smdp_gae(r, d, v, gamma=0.95, lam=lam, last_value=0.0)
        assert np.allclose(adv, 0.0, atol=1e-9), lam


def test_unequal_deltas_change_discount():
    """Longer sojourn -> stronger discount on the bootstrap term."""
    short = smdp_gae([0.0], [0.1], [0.0], 0.9, 1.0, last_value=1.0)[0][0]
    long = smdp_gae([0.0], [3.0], [0.0], 0.9, 1.0, last_value=1.0)[0][0]
    assert short > long  # 0.9**0.1 > 0.9**3.0
