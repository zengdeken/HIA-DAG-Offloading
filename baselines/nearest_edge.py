from .base import RulePolicy


class NearestEdge(RulePolicy):
    name = "nearest_edge"

    def act(self, env):
        out = {}
        for tid in env.get_ready_tasks():
            m = env.app_of[tid].nearest_edge
            out[tid] = 1 + m
        return out
