# Framework-free exports (numpy only) are always available.
from .gae import smdp_gae, discounted_return

# torch-dependent modules are guarded so a numpy-only environment (e.g. Phase-1
# validation without torch) can still `import algorithms.gae`.
try:
    from .rollout_buffer import EpisodeTrace, RolloutBuffer
    from .ppo import PPOConfig, ppo_update
    from .trainer import TrainConfig, train, collect_episode, evaluate
except ModuleNotFoundError:  # torch not installed
    pass
