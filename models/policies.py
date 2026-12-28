"""Uniform policy wrappers over the three Phase-2 networks.

Every policy exposes the same interface so the PPO trainer is network-agnostic:

    actions, a, logp, value = policy.step(obs)     # sampling, no grad
    logp, entropy, value    = policy.evaluate(obs, a)   # with grad (PPO update)

`obs` is a numpy GraphObs (envs.featurizer). Conversion to torch tensors lives
here so the featurizer stays framework-free. Each epoch is processed with a
single forward pass; ready tasks at that epoch are independent action samples
sharing the epoch-level advantage (MAPPO-style; the IA coordinator of Phase 3
will replace independent sampling with arbitration).
"""
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from envs.featurizer import (GraphObs, flat_ready_features, flat_global_vector,
                             flat_dim, global_dim, F_NODE, F_EDGE, F_SRV, F_GLB)
from .actor_critic import GraphActorCritic
from .flat_nets import FlatActorCritic, MappoActorCritic


def _graph_tensors(obs: GraphObs, device) -> Dict[str, torch.Tensor]:
    return dict(
        node_feat=torch.as_tensor(obs.node_feat, device=device),
        edge_index=torch.as_tensor(obs.edge_index, device=device),
        edge_feat=torch.as_tensor(obs.edge_feat, device=device),
        group_id=torch.as_tensor(obs.group_id, device=device),
        ready_idx=torch.as_tensor(obs.ready_idx, device=device),
        ready_mask=torch.as_tensor(obs.ready_mask, device=device),
        server_feat=torch.as_tensor(obs.server_feat, device=device),
        cloud_feat=torch.as_tensor(obs.cloud_feat, device=device),
        global_feat=torch.as_tensor(obs.global_feat, device=device),
        candidate_feat=torch.as_tensor(obs.candidate_feat, device=device),
    )


class BasePolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.device = "cpu"

    def to_device(self, device):
        self.device = device
        return self.to(device)

    def _forward(self, obs: GraphObs):
        raise NotImplementedError

    @torch.no_grad()
    def step(self, obs: GraphObs):
        logits, value = self._forward(obs)
        dist = Categorical(logits=logits)
        a = dist.sample()
        logp = dist.log_prob(a)
        actions = {tid: int(a[r].item())
                   for r, tid in enumerate(obs.ready_tids)}
        return actions, a.detach(), logp.detach(), float(value.item())

    @torch.no_grad()
    def act_greedy(self, obs: GraphObs):
        logits, _ = self._forward(obs)
        a = logits.argmax(dim=-1)
        return {tid: int(a[r].item())
                for r, tid in enumerate(obs.ready_tids)}

    def evaluate(self, obs: GraphObs, actions: torch.Tensor):
        logits, value = self._forward(obs)
        dist = Categorical(logits=logits)
        return dist.log_prob(actions), dist.entropy(), value


class GraphPolicy(BasePolicy):
    name = "gat_ppo"

    def __init__(self, hidden=64, heads=4, gat_layers=2):
        super().__init__()
        self.net = GraphActorCritic(F_NODE, F_EDGE, F_SRV, F_GLB,
                                    hidden=hidden, heads=heads,
                                    gat_layers=gat_layers)

    def _forward(self, obs):
        return self.net(_graph_tensors(obs, self.device))


class FlatPolicy(BasePolicy):
    name = "ppo_flat"

    def __init__(self, n_actions, max_servers, hidden=128):
        super().__init__()
        self.max_servers = max_servers
        self.net = FlatActorCritic(flat_dim(max_servers), n_actions, hidden)

    def _forward(self, obs):
        flat = torch.as_tensor(flat_ready_features(obs, self.max_servers),
                               device=self.device)
        mask = torch.as_tensor(obs.ready_mask, device=self.device)
        return self.net(dict(flat_feat=flat, ready_mask=mask))


class MappoPolicy(BasePolicy):
    name = "mappo"

    def __init__(self, n_actions, max_servers, hidden=128):
        super().__init__()
        self.max_servers = max_servers
        self.net = MappoActorCritic(flat_dim(max_servers),
                                    global_dim(max_servers), n_actions, hidden)

    def _forward(self, obs):
        flat = torch.as_tensor(flat_ready_features(obs, self.max_servers),
                               device=self.device)
        gvec = torch.as_tensor(flat_global_vector(obs, self.max_servers),
                               device=self.device)
        mask = torch.as_tensor(obs.ready_mask, device=self.device)
        return self.net(dict(flat_feat=flat, ready_mask=mask, global_vec=gvec))


def build_policy(name: str, env, cfg: dict):
    """Factory. `max_servers` for flat/mappo fixes their (non-transferable)
    action head; we size it at the current env M."""
    h = cfg.get("model", {}).get("hidden", 64)
    if name == "gat_ppo":
        return GraphPolicy(hidden=h, heads=cfg.get("model", {}).get("heads", 4),
                           gat_layers=cfg.get("model", {}).get("gat_layers", 2))
    if name == "ppo_flat":
        return FlatPolicy(env.n_actions, max_servers=env.M, hidden=128)
    if name == "mappo":
        return MappoPolicy(env.n_actions, max_servers=env.M, hidden=128)
    raise ValueError(f"unknown policy '{name}'")
