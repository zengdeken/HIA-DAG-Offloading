from .base import RulePolicy


class HEFT(RulePolicy):
    """Online adaptation of HEFT (Topcuoglu et al., 1999) for the
    event-driven MEC-DAG environment.

    Two phases of the classic algorithm are preserved:
      1. Priority phase: ready tasks are processed in decreasing upward rank
         (the environment-precomputed ``critical_score``).
      2. Processor-selection phase: each task is assigned to the feasible
         action minimising an earliest-finish-time (EFT) estimate
         (communication + queueing + execution from ``env.estimate_action``),
         with same-epoch provisional assignments adding a queue increment and
         consuming admission capacity so that later tasks in the same decision
         epoch see the contention.

    Unlike the offline original, rank computation and EFT use the live state:
    the environment re-triggers decisions whenever tasks become ready, which
    is the standard way HEFT is adapted to online settings.
    """
    name = "heft"

    def act(self, env) -> dict:
        ready = sorted(env.get_ready_tasks())
        if not ready:
            return {}
        M = int(env.M)
        CLOUD = M + 1

        # Phase 1: upward-rank priority.
        order = sorted(ready, key=lambda t: -float(env.tasks[t].critical_score))

        # Phase 2: EFT-based processor selection with provisional state.
        edge_free = [int(x) for x in env.pool.capacities(env.t)]
        cloud_free = int(env.pool.cloud_capacity(env.t))
        prov_wait = [0.0] * (M + 2)  # provisional queued work per action

        actions = {}
        for tid in order:
            mask = env.action_mask(tid)
            best_a, best_eft, best_est = 0, float("inf"), None
            for a in range(M + 2):
                if not bool(mask[a]):
                    continue
                if 1 <= a <= M:
                    if edge_free[a - 1] <= 0:
                        continue
                elif a == CLOUD and cloud_free <= 0:
                    continue
                est = env.estimate_action(tid, a)
                eft = float(est["total_time"]) + prov_wait[a]
                if eft < best_eft:
                    best_eft, best_a, best_est = eft, a, est
            # The environment guarantees local feasibility; keep a guard for
            # degenerate masks.
            if best_est is None:
                best_a = 0
                best_est = env.estimate_action(tid, 0)

            actions[tid] = int(best_a)
            if 1 <= best_a <= M:
                edge_free[best_a - 1] -= 1
                prov_wait[best_a] += float(best_est["exec_time"])
            elif best_a == CLOUD:
                cloud_free -= 1
                prov_wait[best_a] += float(best_est["exec_time"])
        return actions
