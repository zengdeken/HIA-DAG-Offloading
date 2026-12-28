from .base import RulePolicy


class LeastLoaded(RulePolicy):
    """Offload to the edge server with the earliest available_time.
    All ready tasks in one epoch choose from the same snapshot -> this is the
    herd-effect the IA coordinator (Phase 3) fixes; serves as its motivating
    baseline."""
    name = "least_loaded"

    def act(self, env):
        m_best = min(range(env.M),
                     key=lambda m: env.pool.edges[m].available_time)
        return {tid: 1 + m_best for tid in env.get_ready_tasks()}
