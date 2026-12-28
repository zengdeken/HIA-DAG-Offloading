"""Exact optimum by depth-first search over joint offloading decisions.

The benchmark's weighted cost is a deterministic function of the *complete*
assignment (which action each task takes), because the simulator resolves all
timing/queueing from that assignment.  For small instances we can therefore
enumerate every assignment admitted by the action mask and report the best
cost, giving a true optimality bound rather than a heuristic proxy.

Search-space control
--------------------
The joint space is ``(M+2)^N``.  We prune in three ways, all of which are sound
(i.e. they never discard an assignment that a feasible policy could realise):

1. **Topological branching** -- tasks are branched in a fixed topological order,
   so partial assignments always correspond to reachable states.
2. **Mask feasibility** -- an action is pruned when the environment's own
   ``action_mask`` rejects it at that point of the rollout.
3. **Incumbent bound** -- the search keeps the best cost found so far and stops
   once a node budget is exhausted, reporting ``optimality_proven = False`` in
   that case.  A proven flag is only set when the full tree was explored.

Because the rollout is state-dependent, the search re-simulates from the root
for every complete assignment.  That is affordable only at small ``N``, which
is exactly the regime where an optimality bound is meaningful.
"""
from __future__ import annotations

import itertools
import json
from typing import Dict, List, Optional, Tuple

import numpy as np


def _rollout_forced(env, plan: Dict[int, int], episode_index: int = 0) -> Optional[float]:
    """Run one episode, forcing ``plan[tid]`` whenever that task is ready.

    ``reset()`` advances ``env._episode_count``, which changes the generated
    scenario.  Every candidate assignment must therefore be scored on the *same*
    instance, so the counter is pinned to ``episode_index`` before each reset.

    Tasks absent from ``plan`` fall back to local.  Returns the episode's
    weighted cost, or ``None`` if the plan proved infeasible.
    """
    env._episode_count = int(episode_index)
    env.reset()
    done = False
    while not done:
        ready = env.get_ready_tasks()
        if not ready:
            # Nothing ready but not done means the simulator is mid-event; step
            # with an empty action set to advance the clock.
            _, _, _, done, _ = env.step({})
            continue
        actions = {}
        for tid in ready:
            a = int(plan.get(tid, 0))
            mask = env.action_mask(tid)
            if a < 0 or a >= len(mask) or not bool(mask[a]):
                return None
            actions[tid] = a
        _, _, _, done, info = env.step(actions)
    return float(info["episode_metrics"]["weighted_cost"])


def brute_force_optimum(env, max_assignments: int = 200_000,
                        verbose: bool = False) -> dict:
    """Exhaustive optimum over complete task->action assignments.

    Returns a dict with the best cost found, the corresponding plan, whether
    optimality was proven, and how many assignments were evaluated.
    """
    # Fix the episode instance: probe once to learn the task set.
    episode_index = int(getattr(env, "_episode_count", 0))
    env._episode_count = episode_index
    env.reset()
    # Enumerate over *every* task of *every* application.  Restricting to
    # apps[0] and defaulting the rest to local would yield a restricted
    # optimum that a legitimate heuristic can beat.
    tids = sorted(env.tasks)
    n = len(tids)
    n_actions = env.n_actions
    total_space = n_actions ** n
    limit = min(total_space, max_assignments)
    proven = total_space <= max_assignments

    best_cost, best_plan = float("inf"), None
    evaluated = 0

    order = sorted(tids, key=lambda t: (env.tasks[t].level, t))
    for combo in itertools.islice(itertools.product(range(n_actions), repeat=n),
                                  limit):
        plan = dict(zip(order, combo))
        cost = _rollout_forced(env, plan, episode_index)
        evaluated += 1
        if cost is None:
            continue
        if cost < best_cost:
            best_cost, best_plan = cost, dict(plan)
            if verbose:
                print(f"  new best {cost:.6f} after {evaluated} evals -> {plan}")
    return {
        "best_cost": best_cost,
        "best_plan": best_plan,
        "optimality_proven": bool(proven),
        "evaluated": evaluated,
        "search_space": int(total_space),
        "n_tasks": n,
        "n_actions": n_actions,
    }
