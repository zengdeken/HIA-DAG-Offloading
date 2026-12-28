"""Tests for the additional scheduling baselines and the optimality bound.

Run from the project root::

    python -m pytest baseline_repro/tests_extra_baselines.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baselines import CPOP, DLS, HEFT, PEFT, run_episode  # noqa: E402
from baselines.optimal_bound import _rollout_forced, brute_force_optimum  # noqa: E402
from envs.mec_dag_env import MecDagEnv  # noqa: E402
from utils.config_loader import load_config  # noqa: E402


def _tiny_cfg():
    cfg = load_config("configs/conflict_stress_cost_stable.yaml")
    cfg["env"]["n_apps"] = 1
    cfg["env"]["tasks_per_app"] = [4, 4]
    cfg["env"]["n_layers"] = [2, 2]
    cfg["env"]["n_edges"] = 2
    return cfg


@pytest.fixture()
def env():
    return MecDagEnv(_tiny_cfg(), seed=2000003)


@pytest.mark.parametrize("policy_cls", [HEFT, PEFT, CPOP, DLS])
def test_policy_emits_feasible_actions(env, policy_cls):
    """Every emitted action must pass the environment's own feasibility mask."""
    policy = policy_cls()
    env._episode_count = 0
    env.reset()
    done = False
    while not done:
        ready = env.get_ready_tasks()
        if not ready:
            _, _, _, done, _ = env.step({})
            continue
        actions = policy.act(env)
        assert set(actions) == set(ready), "policy must cover the whole ready set"
        for tid, a in actions.items():
            mask = env.action_mask(tid)
            assert 0 <= a < len(mask)
            assert bool(mask[a]), f"{policy.name} emitted infeasible action {a}"
        _, _, _, done, _ = env.step(actions)


@pytest.mark.parametrize("policy_cls", [HEFT, PEFT, CPOP, DLS])
def test_episode_runs_to_completion(env, policy_cls):
    env._episode_count = 0
    metrics, transitions = run_episode(env, policy_cls())
    assert metrics["weighted_cost"] > 0
    assert len(transitions) > 0


def test_optimal_bound_is_a_lower_bound(env):
    """No heuristic may beat a *proven* optimum on the same instance."""
    env._episode_count = 0
    opt = brute_force_optimum(env, max_assignments=100_000)
    assert opt["optimality_proven"], "instance should be small enough to solve exactly"

    for policy_cls in [HEFT, PEFT, CPOP, DLS]:
        env._episode_count = 0
        metrics, _ = run_episode(env, policy_cls())
        assert metrics["weighted_cost"] >= opt["best_cost"] - 1e-9, (
            f"{policy_cls.name} beat the proven optimum "
            f"({metrics['weighted_cost']:.6f} < {opt['best_cost']:.6f})"
        )


def test_optimal_plan_reproduces_its_reported_cost(env):
    """The winning plan must re-simulate to exactly the reported optimum."""
    env._episode_count = 0
    opt = brute_force_optimum(env, max_assignments=100_000)
    again = _rollout_forced(env, opt["best_plan"], 0)
    assert again == pytest.approx(opt["best_cost"], rel=1e-12)


def test_rollout_is_pinned_to_one_instance(env):
    """Scoring the same plan repeatedly must not drift to another scenario."""
    plan = {0: 1, 1: 2, 2: 1, 3: 0}
    values = [_rollout_forced(env, plan, 0) for _ in range(3)]
    assert len(set(values)) == 1
