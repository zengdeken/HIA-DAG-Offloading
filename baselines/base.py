class RulePolicy:
    """Interface: act(env) -> {tid: action} covering env.get_ready_tasks()."""
    name = "rule"

    def act(self, env) -> dict:
        raise NotImplementedError


def run_episode(env, policy):
    """Roll one full episode; returns (episode_metrics, trajectory_summary)."""
    env.reset()
    transitions = []
    done = False
    while not done:
        actions = policy.act(env)
        _, r, delta, done, info = env.step(actions)
        transitions.append(dict(r=r, delta=delta,
                                finish_events=info["finish_events"]))
    return info["episode_metrics"], transitions
