import copy

from baselines import LocalOnly, CloudOnly, LeastLoaded, run_episode
from envs.mec_dag_env import MecDagEnv
from utils.config_loader import load_config

CFG = load_config("configs/small.yaml")


def test_app_rewards_in_unit_interval_and_stream_consistent():
    env = MecDagEnv(CFG, seed=9)
    metrics, transitions = run_episode(env, LeastLoaded())
    for rec in env.metrics.app_records:
        assert 0.0 < rec["R"] <= 1.0
    stream = sum(tr["r"] for tr in transitions)
    assert abs(stream - metrics["mean_app_reward"]) < 1e-9


def test_tight_deadline_triggers_violation():
    cfg = copy.deepcopy(CFG)
    cfg["env"]["deadline_tightness"] = [0.05, 0.06]
    env = MecDagEnv(cfg, seed=9)
    metrics, _ = run_episode(env, LocalOnly())
    assert metrics["deadline_violation_ratio"] > 0.5


def test_offloading_beats_local_on_latency():
    m_local, _ = run_episode(MecDagEnv(CFG, seed=21), LocalOnly())
    m_ll, _ = run_episode(MecDagEnv(CFG, seed=21), LeastLoaded())
    assert m_ll["makespan"] < m_local["makespan"]



def test_neg_cost_training_stream_matches_mean_cost():
    cfg = copy.deepcopy(CFG)
    cfg.setdefault("reward", {})["train_signal"] = "neg_cost"
    env = MecDagEnv(cfg, seed=9)
    metrics, transitions = run_episode(env, LeastLoaded())
    stream = sum(tr["r"] for tr in transitions)
    assert abs(stream + metrics["weighted_cost"]) < 1e-9
