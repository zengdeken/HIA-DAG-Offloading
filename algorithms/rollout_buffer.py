"""Rollout storage + SMDP-GAE finalization (doc section 13: rollout_buffer).

One "record" == one decision epoch. Each record holds the numpy GraphObs, the
sampled actions for that epoch's ready tasks, their intention log-probs (doc
8.3: PPO ratio uses the intention log-prob), the epoch state-value, and the
advantage / return filled in by smdp_gae. Re-forwarding the stored obs during
the update keeps Phase-2 simple and correct; batching is a later optimization.
"""
from dataclasses import dataclass, field
from typing import List

import numpy as np
import torch

from .gae import smdp_gae


@dataclass
class EpisodeTrace:
    obs: list = field(default_factory=list)
    actions: list = field(default_factory=list)      # tensors [R]
    logp: list = field(default_factory=list)         # tensors [R]
    values: list = field(default_factory=list)       # floats
    rewards: list = field(default_factory=list)
    deltas: list = field(default_factory=list)
    coord_records: list = field(default_factory=list)

    def add(self, obs, a, logp, value, r, delta, coord_record=None):
        self.obs.append(obs); self.actions.append(a); self.logp.append(logp)
        self.values.append(value); self.rewards.append(r); self.deltas.append(delta)
        self.coord_records.append(coord_record)


class RolloutBuffer:
    def __init__(self):
        self.records: List[dict] = []
        self._episode_id = 0  # armU: per-episode advantage normalisation

    def add_episode(self, tr: EpisodeTrace, gamma: float, lam: float):
        adv, ret = smdp_gae(tr.rewards, tr.deltas, tr.values, gamma, lam,
                            last_value=0.0)
        eid = self._episode_id
        self._episode_id += 1
        for n in range(len(tr.rewards)):
            self.records.append(dict(
                obs=tr.obs[n], actions=tr.actions[n], logp=tr.logp[n],
                episode=eid,
                adv=float(adv[n]), ret=float(ret[n]),
                coord_record=(tr.coord_records[n] if tr.coord_records else None)))

    def normalize_advantages(self, mode: str = "global"):
        if not self.records:
            return
        a = np.asarray([r["adv"] for r in self.records], dtype=np.float64)
        if str(mode) == "per_episode":
            gscale = float(a.std()) + 1e-8
            groups = {}
            for rec in self.records:
                groups.setdefault(rec.get("episode", 0), []).append(rec)
            for _, rs in groups.items():
                av = np.asarray([r["adv"] for r in rs], dtype=np.float64)
                sd = float(av.std())
                if av.size < 2 or sd < 1e-6:
                    z = av / gscale
                else:
                    z = (av - av.mean()) / (sd + 1e-8)
                for rec, v in zip(rs, z):
                    rec["adv_n"] = float(v)
            return
        a = (a - a.mean()) / (a.std() + 1e-8)
        for rec, v in zip(self.records, a):
            rec["adv_n"] = float(v)

    def __len__(self):
        return len(self.records)
