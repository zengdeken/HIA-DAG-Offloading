"""Potential-Based Reward Shaping for the SMDP (Phase 4, framework-free core).

A structural potential Phi(s) (the GAT-RGD network, models.potential) is turned
into a per-epoch shaping term and added to the sparse team reward:

    F_n        = gamma_n * Phi(s_{n+1}) - Phi(s_n),     gamma_n = gamma ** Delta_n
    r'_n       = r_n + coef * F_n
    Phi(s_N)   = 0   (episodic terminal)

This module is pure numpy so the three theoretical guarantees can be unit-tested
without torch and reused verbatim inside the trainer:

* Theorem 1 (policy invariance).  The time-discounted shaped return satisfies
      G'_0 = sum_n gamma^{t_n} r'_n = G_0 - coef * Phi(s_0).
  Phi(s_0) depends only on the initial state, so it is a policy-independent
  constant offset; the optimal policy (and every advantage, see Prop 3) is
  unchanged. SMDP analogue of Ng, Harada & Russell (1999).

* Proposition 2 (boundedness).  The cumulative time-discounted shaping reward
  telescopes to a quantity that depends ONLY on the endpoints:
      sum_n gamma^{t_n} F_n = gamma^{t_N} Phi(s_N) - Phi(s_0) = -Phi(s_0).
  Hence it is bounded by |Phi(s_0)| regardless of trajectory length / sojourn
  times -> shaping can never inject unbounded reward or create reward cycles.

* Proposition 3 (GAE consistency).  With the shaped value V'(s) = V(s) - Phi(s),
  the SMDP-GAE TD residual is identical: delta'_n = delta_n, hence the GAE
  advantages are invariant (A'_n = A_n) and the critic targets merely shift by
  -Phi. This is verified numerically against algorithms.gae.smdp_gae in
  tests/test_pbrs.py. (coef=1 for the exact-PBRS guarantees; coef!=1 keeps
  policy invariance but rescales the shaping signal.)
"""
from typing import List, Sequence

import numpy as np


def _gamma_n(gamma: float, delta: float) -> float:
    return gamma ** delta


def shaping_terms(deltas: Sequence[float], phis: Sequence[float], gamma: float,
                  terminal_phi: float = 0.0) -> np.ndarray:
    """Per-epoch PBRS term F_n = gamma_n * Phi(s_{n+1}) - Phi(s_n)  [N].

    phis = [Phi(s_0), ..., Phi(s_{N-1})]; Phi(s_N) = terminal_phi (0 episodic).
    """
    N = len(deltas)
    assert len(phis) == N, "phis must align with deltas (one per epoch)"
    F = np.empty(N, dtype=np.float64)
    for n in range(N):
        phi_next = phis[n + 1] if n + 1 < N else terminal_phi
        F[n] = _gamma_n(gamma, deltas[n]) * phi_next - phis[n]
    return F


def shaped_rewards(rewards: Sequence[float], deltas: Sequence[float],
                   phis: Sequence[float], gamma: float, coef: float = 1.0,
                   terminal_phi: float = 0.0) -> np.ndarray:
    """r'_n = r_n + coef * F_n  [N]."""
    r = np.asarray(rewards, dtype=np.float64)
    F = shaping_terms(deltas, phis, gamma, terminal_phi)
    return r + coef * F


def time_discounted_shaping_sum(deltas: Sequence[float], phis: Sequence[float],
                                gamma: float, terminal_phi: float = 0.0) -> float:
    """sum_n gamma^{t_n} F_n, where t_n = sum_{k<n} Delta_k. By telescoping this
    equals gamma^{t_N} * terminal_phi - Phi(s_0)  (Proposition 2)."""
    N = len(deltas)
    total, t = 0.0, 0.0
    F = shaping_terms(deltas, phis, gamma, terminal_phi)
    for n in range(N):
        total += (gamma ** t) * F[n]
        t += deltas[n]
    return float(total)


def shaped_return(rewards: Sequence[float], deltas: Sequence[float],
                  gamma: float) -> float:
    """Time-discounted episodic return G_0 = sum_n gamma^{t_n} r_n (no shaping).
    Used by the Theorem-1 test to check G'_0 = G_0 - coef*Phi(s_0)."""
    total, t = 0.0, 0.0
    for n in range(len(rewards)):
        total += (gamma ** t) * rewards[n]
        t += deltas[n]
    return float(total)
