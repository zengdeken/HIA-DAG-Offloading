import numpy as np

from baselines import RULE_POLICIES, run_episode
from envs.mec_dag_env import MecDagEnv
from utils.config_loader import load_config

CFG = load_config("configs/small.yaml")


def test_rule_policies_complete_episodes():
    for P in RULE_POLICIES:
        env = MecDagEnv(CFG, seed=7)
        metrics, transitions = run_episode(env, P())
        assert all(n.status == "finished" for n in env.tasks.values()), P.name
        assert metrics["makespan"] > 0
        deltas = np.array([tr["delta"] for tr in transitions])
        assert (deltas >= -1e-9).all()
        assert abs(deltas.sum() - metrics["makespan"]) < 1e-6, P.name


def test_joint_action_must_cover_ready_set():
    env = MecDagEnv(CFG, seed=7)
    env.reset()
    ready = env.get_ready_tasks()
    try:
        env.step({ready[0]: 0})
        raised = False
    except AssertionError:
        raised = True
    assert raised


def test_fcfs_no_overlap_on_each_edge_server():
    from baselines import LeastLoaded
    env = MecDagEnv(CFG, seed=11)
    run_episode(env, LeastLoaded())
    per_server = {}
    for n in env.tasks.values():
        if n.location and n.location[0] == "edge":
            per_server.setdefault(n.location[1], []).append(
                (n.start_time, n.finish_time))
    for m, ivals in per_server.items():
        ivals.sort()
        for (s1, f1), (s2, f2) in zip(ivals, ivals[1:]):
            assert s2 >= f1 - 1e-9, f"overlap on edge {m}"


def test_capacities_interface():
    env = MecDagEnv(CFG, seed=5)
    env.reset()
    caps = env.capacities()
    assert len(caps) == env.M and all(c >= 0 for c in caps)
