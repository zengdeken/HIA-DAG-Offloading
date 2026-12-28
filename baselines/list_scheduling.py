"""Additional scheduling-heuristic baselines: PEFT, CPOP, DLS.

All three follow the same two-phase list-scheduling skeleton as
``baselines/heft.py`` so that the comparison isolates *the priority rule and the
processor-selection rule*, not the surrounding harness.  In particular they
reuse the host's admission-capacity bookkeeping (``edge_free`` /
``prov_wait``) verbatim, which makes them capacity-aware in exactly the same
sense as the existing HEFT baseline.

Priority rules
--------------
PEFT  -- decreasing optimistic remaining path length (OCT-max).
CPOP  -- tasks on the critical path first, then remaining tasks by upward rank.
DLS   -- dynamic level: upward rank minus the earliest start time achievable on
         the candidate processor, recomputed from the live provisional state.

Processor-selection rules
-------------------------
PEFT / DLS choose the action minimising earliest finish time (as HEFT does),
PEFT using the OCT-informed priority and DLS the dynamic-level priority.
CPOP pins critical-path tasks to one processor and applies EFT to the rest.
"""
from __future__ import annotations

from .base import RulePolicy
from .dag_priority import critical_path_processor, critical_path_tasks, oct_priority


class _CapacityAwareListScheduler(RulePolicy):
    """Shared scaffold: provisional capacity accounting + EFT selection."""

    def _priority_order(self, env, ready):
        raise NotImplementedError

    def _forced_action(self, env, tid, app):
        return None

    def act(self, env) -> dict:
        ready = sorted(env.get_ready_tasks())
        if not ready:
            return {}

        M = int(env.M)
        CLOUD = M + 1
        order = self._priority_order(env, ready)

        edge_free = [int(x) for x in env.pool.capacities(env.t)]
        cloud_free = int(env.pool.cloud_capacity(env.t))
        prov_wait = [0.0] * (M + 2)

        actions = {}
        for tid in order:
            forced = self._forced_action(env, tid, env.app_of[tid])
            mask = env.action_mask(tid)

            candidates = [forced] if forced is not None else range(M + 2)
            best_a, best_eft, best_est = None, float("inf"), None
            for a in candidates:
                a = int(a)
                if a < 0 or not bool(mask[a]):
                    continue
                if 1 <= a <= M and edge_free[a - 1] <= 0:
                    continue
                if a == CLOUD and cloud_free <= 0:
                    continue
                est = env.estimate_action(tid, a)
                eft = float(est["total_time"]) + prov_wait[a]
                if eft < best_eft:
                    best_eft, best_a, best_est = eft, a, est

            if best_est is None:
                # The environment always leaves local feasible; fall back to it
                # rather than emitting an infeasible action.
                best_a, best_est = 0, env.estimate_action(tid, 0)

            actions[tid] = int(best_a)
            if 1 <= best_a <= M:
                edge_free[best_a - 1] -= 1
                prov_wait[best_a] += float(best_est["exec_time"])
            elif best_a == CLOUD:
                cloud_free -= 1
                prov_wait[best_a] += float(best_est["exec_time"])

        return actions


class PEFT(_CapacityAwareListScheduler):
    """Predict Earliest Finish Time (Arabnejad & Barbosa, TPDS 2014).

    Priority is the optimistic remaining path length from the OCT; processor
    selection is the standard EFT rule.  Reported to dominate HEFT on makespan
    across heterogeneous-computing benchmarks.
    """
    name = "peft"

    def _priority_order(self, env, ready):
        by_app = {}
        for tid in ready:
            by_app.setdefault(env.app_of[tid].app_id, []).append(tid)
        scored = []
        for app_id, tids in by_app.items():
            app = next(env.app_of[t] for t in tids)
            prio = oct_priority(env, app)
            scored.extend(((prio[t], t) for t in tids))
        return [t for _, t in sorted(scored, key=lambda p: (-p[0], p[1]))]


class CPOP(_CapacityAwareListScheduler):
    """Critical-Path On-a-Processor (Kwok & Ahmad, CSUR 1999).

    Critical-path tasks are pinned to the single processor that minimises the
    path's summed execution cost; all other tasks keep the upward-rank priority
    and EFT processor selection.
    """
    name = "cpop"

    def _priority_order(self, env, ready):
        scored = []
        for tid in ready:
            app = env.app_of[tid]
            on_cp = tid in critical_path_tasks(env, app)
            scored.append((0 if on_cp else 1,
                           -float(env.tasks[tid].critical_score), tid))
        return [t for _, _, t in sorted(scored)]

    def _forced_action(self, env, tid, app):
        if tid in critical_path_tasks(env, app):
            return critical_path_processor(env, app)
        return None


class DLS(_CapacityAwareListScheduler):
    """Dynamic Level Scheduling (Sih & Lee, TPDS 1993), online adaptation.

    Priority is the dynamic level recomputed from live provisional state::

        DL(i) = SL(i) - EST(i),   EST(i) = comm(i, a*) + provisional wait(a*)

    where SL(i) is the DAG's upward rank and a* is the task's currently best
    feasible processor under the EFT rule.  A high-rank task whose preferred
    processor is congested therefore loses priority to a lower-rank task that
    can start immediately -- which is the property that distinguishes DLS from
    static HEFT.

    Deviation from the 1993 original, stated explicitly for the fairness
    protocol: the original selects the (task, processor) pair jointly by
    maximising ``SL(i) - EST(i, p)``.  Against a *local* processor whose
    communication cost is identically zero, that rule always awards the maximum
    dynamic level to local execution and collapses to local-only in this
    environment (verified: 169/169 actions local).  We therefore keep the
    dynamic level as the task-ordering criterion and let the processor be
    chosen by EFT, which is the standard way list schedulers are deployed
    online and preserves DLS's defining dynamic-priority behaviour.
    """
    name = "dls"

    def act(self, env) -> dict:
        ready = sorted(env.get_ready_tasks())
        if not ready:
            return {}

        M = int(env.M)
        CLOUD = M + 1
        edge_free = [int(x) for x in env.pool.capacities(env.t)]
        cloud_free = int(env.pool.cloud_capacity(env.t))
        prov_wait = [0.0] * (M + 2)

        remaining = list(ready)
        actions = {}

        while remaining:
            # Step 1: EFT processor for every remaining task, plus its EST.
            best_action, est_start = {}, {}
            for tid in remaining:
                mask = env.action_mask(tid)
                pick_a, pick_eft, pick_start = None, float("inf"), 0.0
                for a in range(M + 2):
                    if not bool(mask[a]):
                        continue
                    if 1 <= a <= M and edge_free[a - 1] <= 0:
                        continue
                    if a == CLOUD and cloud_free <= 0:
                        continue
                    est = env.estimate_action(tid, a)
                    eft = float(est["total_time"]) + prov_wait[a]
                    if eft < pick_eft:
                        pick_a, pick_eft = a, eft
                        pick_start = float(est["comm_time"]) + prov_wait[a]
                best_action[tid] = pick_a
                est_start[tid] = pick_start

            # Step 2: highest dynamic level among tasks that have a feasible slot.
            feasible = [t for t in remaining if best_action[t] is not None]
            if not feasible:
                for tid in remaining:
                    actions[tid] = 0
                break

            tid = max(feasible, key=lambda t: (
                float(env.tasks[t].critical_score) - est_start[t], -t))
            a = int(best_action[tid])
            actions[tid] = a
            est = env.estimate_action(tid, a)
            if 1 <= a <= M:
                edge_free[a - 1] -= 1
                prov_wait[a] += float(est["exec_time"])
            elif a == CLOUD:
                cloud_free -= 1
                prov_wait[a] += float(est["exec_time"])
            remaining.remove(tid)

        return actions
