"""SMDP Generalized Advantage Estimation (doc section 7.3).

Decision epochs are NOT equally spaced in physical time; the per-epoch sojourn
time Delta_n enters the discount as gamma_n = gamma ** Delta_n. This module is
framework-agnostic (operates on python floats / numpy arrays) so the identity

    delta_n = r_n + gamma_n V(s_{n+1}) - V(s_n)
    A_n     = delta_n + gamma_n * lam * A_{n+1}
    G_n     = A_n + V(s_n)        (bootstrapped return target for the critic)

can be unit-tested without torch, and reused verbatim inside the PPO update.

Terminal handling: the value bootstrap past the last epoch is V(s_N) = 0
(episodic). Pass `last_value=0.0` unless truncating a non-terminal rollout.
"""
from typing import List, Tuple

import numpy as np


def smdp_gae(rewards: List[float], deltas: List[float], values: List[float],
             gamma: float, lam: float,
             last_value: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """Compute advantages and value targets for one trajectory.

    Args:
        rewards:  r_0..r_{N-1}
        deltas:   Delta_0..Delta_{N-1}  (sojourn times, >= 0)
        values:   V(s_0)..V(s_{N-1})
        gamma:    per-unit-time discount base in (0, 1)
        lam:      GAE lambda in [0, 1]
        last_value: V(s_N) bootstrap (0 for terminal episodes)
    Returns:
        advantages [N], value_targets [N]
    """
    N = len(rewards)
    assert len(deltas) == N and len(values) == N, "ragged trajectory"
    adv = np.zeros(N, dtype=np.float64)
    gae = 0.0
    next_value = last_value
    for n in reversed(range(N)):
        gamma_n = gamma ** deltas[n]
        delta = rewards[n] + gamma_n * next_value - values[n]
        gae = delta + gamma_n * lam * gae
        adv[n] = gae
        next_value = values[n]
    returns = adv + np.asarray(values, dtype=np.float64)
    return adv, returns


def discounted_return(rewards: List[float], deltas: List[float],
                      gamma: float) -> np.ndarray:
    """Monte-Carlo remaining return G_n = sum_{m>=n} gamma^{t_m - t_n} r_m.

    Provided here for Phase-4 RGD supervision (doc 10.5) and for testing the
    GAE bootstrap against the exact MC return when lam=1 and values are exact.
    """
    N = len(rewards)
    out = np.zeros(N, dtype=np.float64)
    running = 0.0
    for n in reversed(range(N)):
        gamma_n = gamma ** deltas[n]
        running = rewards[n] + gamma_n * running
        out[n] = running
    return out
