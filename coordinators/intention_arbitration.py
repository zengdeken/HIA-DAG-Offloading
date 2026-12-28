"""Intention-Arbitration coordinator (Phase 3, torch wrapper).

Wraps any Phase-2 policy and exposes the SAME interface the PPO trainer expects
(`step` / `act_greedy` / `evaluate` / `parameters` / `to_device`), so training
code is unchanged. The only difference from a bare policy:

  * `step` samples per-task INTENTIONS from the policy, then applies the pure
    `arbitrate` projection (K_m admission + preference-aligned fallback) to get
    the EXECUTED joint action that is sent to the environment.
  * the stored action / log-prob returned for the PPO update are the INTENTION
    ones (unchanged) -> the importance ratio uses the intention log-prob
    (doc 8.3); arbitration is part of the environment transition from the
    learner's perspective, so the policy gradient stays well-defined.

`set_progress(frac)` anneals the exploration epsilon used inside arbitration
(subset admission + fallback target), from `epsilon_start` down to `epsilon_end`
over the first `anneal_frac` of training. Epsilon only changes which feasible
action overflow tasks are rerouted to; it never violates a capacity constraint
and never touches the intention log-prob, so PPO correctness is preserved.
"""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from envs.featurizer import GraphObs
from .arbitration import arbitrate

# node_feat column carrying the (normalized) critical-path score; admission
# priority = critical-path-first (HEFT-style), matching the DAG scheduler.
_CRIT_COL = 3
_SLACK_COL = 5


@dataclass
class IAConfig:
    enabled: bool = True
    epsilon_start: float = 0.5
    epsilon_end: float = 0.0
    anneal_frac: float = 0.6      # backward-compatible fractional schedule
    anneal_iters: int = 0          # optional absolute-iteration schedule

    @classmethod
    def from_cfg(cls, cfg: dict, **ov):
        ia = cfg.get("ia", {})
        kw = dict(enabled=bool(ia.get("enabled", True)),
                  epsilon_start=float(ia.get("epsilon_start", 0.5)),
                  epsilon_end=float(ia.get("epsilon_end", 0.0)),
                  anneal_frac=float(ia.get("anneal_frac", 0.6)),
                  anneal_iters=int(ia.get("anneal_iters", 0)))
        kw.update(ov)
        return cls(**kw)


class IntentionArbitrationCoordinator(nn.Module):
    name = "heuristic_ia"

    def __init__(self, policy: nn.Module, ia_cfg: IAConfig = None, seed: int = 0):
        super().__init__()
        self.policy = policy                      # submodule -> params/to/train
        self.ia = ia_cfg or IAConfig()
        self.epsilon = self.ia.epsilon_start
        self._rng = np.random.default_rng(seed)
        self.last_stats = None

    # --- training-progress hook (epsilon annealing) ----------------------
    def set_iteration(self, iteration: int):
        if self.ia.anneal_iters <= 0:
            return
        x = min(max((int(iteration) - 1) / max(self.ia.anneal_iters, 1), 0.0), 1.0)
        self.epsilon = self.ia.epsilon_start + x * (
            self.ia.epsilon_end - self.ia.epsilon_start
        )

    def set_progress(self, frac: float):
        if self.ia.anneal_frac <= 0:
            self.epsilon = self.ia.epsilon_end
            return
        k = max(0.0, 1.0 - frac / self.ia.anneal_frac)
        self.epsilon = self.ia.epsilon_end + (
            self.ia.epsilon_start - self.ia.epsilon_end
        ) * k

    # --- delegations so the trainer/optimizer see the inner policy -------
    def to_device(self, device):
        self.policy.to_device(device)
        return self.to(device)

    def evaluate(self, obs: GraphObs, actions: torch.Tensor):
        # operates on INTENTION actions -> PPO ratio uses intention log-prob
        return self.policy.evaluate(obs, actions)

    # --- helpers ----------------------------------------------------------
    def _urgency(self, obs: GraphObs) -> np.ndarray:
        if len(obs.ready_idx) == 0:
            return np.zeros(0, dtype=float)
        nf = obs.node_feat[obs.ready_idx]
        crit = nf[:, _CRIT_COL].astype(float)
        slack = nf[:, _SLACK_COL].astype(float)
        # critical-path-first, with a bump for tasks already past slack (<0)
        return crit + np.clip(-slack, 0.0, None)

    def _arbitrate(self, obs: GraphObs, intended_t: torch.Tensor,
               logits: torch.Tensor, epsilon: float):
        intended = intended_t.detach().cpu().numpy().astype(int)
        lg = logits.detach().cpu().numpy()
        mask = obs.ready_mask
        free = obs.free_slots if obs.free_slots is not None \
            else np.full(obs.server_feat.shape[0], 1 << 30, dtype=np.int64)
        executed, stats = arbitrate(
            intended, lg, mask, free, urgency=self._urgency(obs),
            epsilon=epsilon, rng=self._rng,
            cloud_slots=getattr(obs, "cloud_free_slots", None),
        )
        self.last_stats = stats
        return {tid: int(executed[r]) for r, tid in enumerate(obs.ready_tids)}

    # --- policy interface -------------------------------------------------
    def step(self, obs: GraphObs):
        logits, value = self.policy._forward(obs)
        dist = Categorical(logits=logits)
        a = dist.sample()                       # intentions [R]
        logp = dist.log_prob(a)
        eps = self.epsilon if self.ia.enabled else 0.0
        executed_actions = self._arbitrate(obs, a, logits, eps)
        return executed_actions, a.detach(), logp.detach(), float(value.item())

    @torch.no_grad()
    def act_greedy(self, obs: GraphObs):
        logits, _ = self.policy._forward(obs)
        a = logits.argmax(-1)                   # greedy intentions
        eps = 0.0                               # no exploration at eval time
        return self._arbitrate(obs, a, logits, eps)


def build_coordinator(policy: nn.Module, cfg: dict, seed: int = 0, **ov):
    return IntentionArbitrationCoordinator(policy, IAConfig.from_cfg(cfg, **ov), seed)
