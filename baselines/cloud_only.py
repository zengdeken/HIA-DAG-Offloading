from .base import RulePolicy


class CloudOnly(RulePolicy):
    name = "cloud_only"

    def act(self, env):
        return {tid: env.CLOUD for tid in env.get_ready_tasks()}
