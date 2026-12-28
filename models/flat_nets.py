"""Non-graph baselines (doc section 15).

FlatActorCritic  -> IPPO/PPO-flat: shared MLP actor over fixed-width per-task
                    features, DECENTRALIZED per-agent value (no global state),
                    FIXED action head (cannot transfer across server count M).
MappoActorCritic -> MAPPO: same flat shared actor, but a CENTRALIZED critic
                    over a pooled global state vector (CTDE).
Both use a fixed M+2 action head sized at the training server count -- they are
the generalization foils contrasted with the pointer-head GraphActorCritic.
"""
import torch
import torch.nn as nn

from .torch_utils import NEG_INF, mlp


class FlatActorCritic(nn.Module):
    def __init__(self, flat_dim, n_actions, hidden=128):
        super().__init__()
        self.actor = mlp([flat_dim, hidden, hidden, n_actions])
        self.critic = mlp([flat_dim, hidden, 1])              # decentralized

    def forward(self, t):
        flat = t["flat_feat"]                                 # [R, flat_dim]
        logits = self.actor(flat).masked_fill(~t["ready_mask"], NEG_INF)
        value = self.critic(flat).squeeze(-1).mean()          # epoch state value
        return logits, value


class MappoActorCritic(nn.Module):
    def __init__(self, flat_dim, global_dim, n_actions, hidden=128):
        super().__init__()
        self.actor = mlp([flat_dim, hidden, hidden, n_actions])
        self.critic = mlp([global_dim, hidden, 1])            # centralized

    def forward(self, t):
        logits = self.actor(t["flat_feat"]).masked_fill(~t["ready_mask"], NEG_INF)
        value = self.critic(t["global_vec"]).squeeze(-1)      # scalar
        return logits, value
