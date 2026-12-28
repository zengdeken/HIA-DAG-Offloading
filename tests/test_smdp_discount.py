"""SMDP discount bookkeeping + numerical pre-validation of Proposition 2."""
import numpy as np

from baselines import LeastLoaded, run_episode
from envs.mec_dag_env import MecDagEnv
from utils.config_loader import load_config

CFG = load_config("configs/small.yaml")
GAMMA = CFG["rl"]["gamma"]


def _episode():
    env = MecDagEnv(CFG, seed=3)
    metrics, transitions = run_episode(env, LeastLoaded())
    return env, transitions


def test_gamma_chain_identity():
    _, transitions = _episode()
    t = 0.0
    for tr in transitions:
        lhs = (GAMMA ** t) * (GAMMA ** tr["delta"])
        t += tr["delta"]
        assert abs(lhs - GAMMA ** t) < 1e-9


def test_shaping_telescoping_dummy_potential():
    env, transitions = _episode()
    rng = np.random.default_rng(0)
    u = {tid: float(rng.uniform(0.1, 1.0)) for tid in env.tasks}

    unfinished = set(env.tasks)
    phi = [-sum(u[t] for t in unfinished)]
    for tr in transitions:
        unfinished -= set(tr["finish_events"])
        phi.append(-sum(u[t] for t in unfinished))
    assert abs(phi[-1]) < 1e-12

    total, t = 0.0, 0.0
    for n, tr in enumerate(transitions):
        g_n = GAMMA ** tr["delta"]
        total += (GAMMA ** t) * (g_n * phi[n + 1] - phi[n])
        t += tr["delta"]
    assert abs(total - (-phi[0])) < 1e-6
