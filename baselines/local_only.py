from .base import RulePolicy


class LocalOnly(RulePolicy):
    name = "local_only"

    def act(self, env):
        return {tid: 0 for tid in env.get_ready_tasks()}
