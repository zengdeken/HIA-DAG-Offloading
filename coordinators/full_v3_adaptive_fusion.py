"""
Full-v3: scale-balanced adaptive fusion for sequential joint arbitration.

Purpose
-------
Full-v2 already fixes the main joint-action bottleneck by performing
candidate-aware sequential arbitration over all ready tasks.  The remaining
failure mode is that a fixed actor prior can dominate the learned coordinator,
especially when the actor strongly suppresses one resource class (e.g. cloud).

This module does NOT:
  * add a cloud bonus,
  * impose a minimum cloud-usage ratio,
  * change the environment/reward,
  * alter PSC,
  * use simulator lookahead.

It only replaces fixed logit fusion

    prior_weight * actor_logits + residual_scale * coordinator_logits

with scale-balanced adaptive fusion

    (1 - g) * z_actor + g * z_coord,

where z_actor and z_coord are standardized over feasible actions and g is
learned from policy-confidence / disagreement / contention statistics.

This keeps the original hierarchical story:
    GAT intentions -> sequential joint arbitration -> PSC
while allowing the coordinator to genuinely override a bad actor prior.

Designed as a small drop-in component for the existing Full-v2
coordinators/learned_arbitration.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


_NEG = -1.0e9
_EPS = 1.0e-6


def masked_standardize(
    logits: torch.Tensor,
    mask: torch.Tensor,
    eps: float = _EPS,
    clip: float = 6.0,
) -> torch.Tensor:
    """Per-row z-score over feasible actions only.

    Args:
        logits: [..., A]
        mask:   same shape, bool; True means feasible.
    """
    if logits.shape != mask.shape:
        raise ValueError(f"logits/mask shape mismatch: {logits.shape} vs {mask.shape}")
    mask = mask.bool()
    m = mask.to(logits.dtype)
    n = m.sum(dim=-1, keepdim=True).clamp_min(1.0)
    mean = (logits * m).sum(dim=-1, keepdim=True) / n
    var = (((logits - mean) ** 2) * m).sum(dim=-1, keepdim=True) / n
    std = torch.sqrt(var + eps)
    z = (logits - mean) / std
    z = torch.clamp(z, -clip, clip)
    return torch.where(mask, z, torch.full_like(z, _NEG))


def _masked_probs(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    safe = torch.where(mask.bool(), logits, torch.full_like(logits, _NEG))
    return F.softmax(safe, dim=-1)


def _entropy_from_probs(p: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    p = torch.where(mask.bool(), p, torch.zeros_like(p))
    return -(p * torch.log(p.clamp_min(_EPS))).sum(dim=-1)


def _normalized_entropy(p: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    h = _entropy_from_probs(p, mask)
    n = mask.to(p.dtype).sum(dim=-1).clamp_min(2.0)
    return h / torch.log(n)


def _top_margin(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    safe = torch.where(mask.bool(), logits, torch.full_like(logits, _NEG))
    top2 = torch.topk(safe, k=min(2, safe.shape[-1]), dim=-1).values
    if safe.shape[-1] == 1:
        return torch.ones_like(top2[..., 0])
    margin = top2[..., 0] - top2[..., 1]
    return torch.tanh(margin / 2.0)


def _js_divergence(p: torch.Tensor, q: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    p = torch.where(mask.bool(), p, torch.zeros_like(p))
    q = torch.where(mask.bool(), q, torch.zeros_like(q))
    m = 0.5 * (p + q)
    kl_pm = (p * (torch.log(p.clamp_min(_EPS)) - torch.log(m.clamp_min(_EPS)))).sum(-1)
    kl_qm = (q * (torch.log(q.clamp_min(_EPS)) - torch.log(m.clamp_min(_EPS)))).sum(-1)
    return 0.5 * (kl_pm + kl_qm)


@dataclass
class FusionDiagnostics:
    gate_mean: float
    actor_entropy: float
    coord_entropy: float
    disagreement_js: float
    actor_coord_top1_disagree: float
    actor_logit_std: float
    coord_logit_std: float

    def as_dict(self, prefix: str = "v3_") -> Dict[str, float]:
        return {
            f"{prefix}gate_mean": self.gate_mean,
            f"{prefix}actor_entropy": self.actor_entropy,
            f"{prefix}coord_entropy": self.coord_entropy,
            f"{prefix}disagreement_js": self.disagreement_js,
            f"{prefix}actor_coord_top1_disagree": self.actor_coord_top1_disagree,
            f"{prefix}actor_logit_std": self.actor_logit_std,
            f"{prefix}coord_logit_std": self.coord_logit_std,
        }


class AdaptivePriorFusion(nn.Module):
    """Learned, scale-balanced fusion of actor and coordinator preferences.

    Gate inputs (all task/epoch-level, no privileged information):
      1. actor normalized entropy
      2. actor top-1 margin
      3. coordinator normalized entropy
      4. actor-vs-coordinator JS disagreement
      5. ready-set pressure  (optional scalar in [0, +inf))
      6. provisional resource-load CV (optional scalar in [0, +inf))

    The gate is intentionally resource-agnostic.  There is no cloud-specific
    bias.  If cloud usage increases, it is because the learned coordinator
    ranks cloud higher for some tasks and is allowed to override the actor.
    """

    def __init__(
        self,
        hidden: int = 32,
        gate_init: float = 0.50,
        gate_min: float = 0.05,
        gate_max: float = 0.95,
        detach_actor_for_gate: bool = True,
        z_clip: float = 6.0,
    ):
        super().__init__()
        if not (0.0 < gate_min < gate_max < 1.0):
            raise ValueError("Require 0 < gate_min < gate_max < 1")
        if not (gate_min < gate_init < gate_max):
            raise ValueError("gate_init must lie inside (gate_min, gate_max)")

        self.gate_min = float(gate_min)
        self.gate_max = float(gate_max)
        self.detach_actor_for_gate = bool(detach_actor_for_gate)
        self.z_clip = float(z_clip)

        self.gate_net = nn.Sequential(
            nn.Linear(6, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

        # Neutral initialization: the first Full-v3 update starts close to a
        # stable 50/50 fusion instead of accidentally becoming actor-only or
        # coordinator-only.  The network then learns the gate through PPO.
        # IMPORTANT: keep the initial gate exactly at ``gate_init`` while
        # still allowing the MLP to become state-dependent.  If both linear
        # layers are initialized to zero, the hidden activation is identically
        # zero and the gate collapses to a learnable global bias.  A small
        # non-zero first layer plus a zero final weight preserves the exact
        # initial gate but gives the final layer a non-zero first-step gradient.
        nn.init.xavier_uniform_(self.gate_net[0].weight, gain=0.1)
        nn.init.zeros_(self.gate_net[0].bias)
        nn.init.zeros_(self.gate_net[2].weight)

        scaled = (gate_init - gate_min) / (gate_max - gate_min)
        scaled = min(max(scaled, 1e-5), 1.0 - 1e-5)
        self.gate_net[2].bias.data.fill_(math.log(scaled / (1.0 - scaled)))

    @staticmethod
    def _as_batch_scalar(
        x: Optional[torch.Tensor],
        like: torch.Tensor,
    ) -> torch.Tensor:
        bshape = like.shape[:-1]
        if x is None:
            return torch.zeros(bshape, dtype=like.dtype, device=like.device)
        x = torch.as_tensor(x, dtype=like.dtype, device=like.device)
        if x.ndim == 0:
            x = x.expand(bshape)
        return x.reshape(bshape)

    def forward(
        self,
        actor_logits: torch.Tensor,
        coordinator_logits: torch.Tensor,
        feasible_mask: torch.Tensor,
        ready_pressure: Optional[torch.Tensor] = None,
        provisional_load_cv: Optional[torch.Tensor] = None,
        return_diagnostics: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[FusionDiagnostics]]:
        if actor_logits.shape != coordinator_logits.shape:
            raise ValueError(
                f"actor/coordinator shape mismatch: "
                f"{actor_logits.shape} vs {coordinator_logits.shape}"
            )
        if actor_logits.shape != feasible_mask.shape:
            raise ValueError(
                f"logit/mask shape mismatch: {actor_logits.shape} vs {feasible_mask.shape}"
            )

        mask = feasible_mask.bool()
        actor_z = masked_standardize(actor_logits, mask, clip=self.z_clip)
        coord_z = masked_standardize(coordinator_logits, mask, clip=self.z_clip)

        # Fusion uses scale-balanced logits, but the gate must see the *raw*
        # preference strength.  Computing entropy/margin after strict z-score
        # normalization erases most confidence-scale information (especially
        # for two-action rows).  Detach only the actor branch so coordinator PPO
        # cannot backpropagate into the decentralized actor through the gate.
        actor_gate_logits = (
            actor_logits.detach() if self.detach_actor_for_gate else actor_logits
        )
        coord_gate_logits = coordinator_logits
        pa = _masked_probs(actor_gate_logits, mask)
        pc = _masked_probs(coord_gate_logits, mask)

        a_ent = _normalized_entropy(pa, mask)
        a_margin = _top_margin(actor_gate_logits, mask)
        c_ent = _normalized_entropy(pc, mask)
        js = _js_divergence(pa, pc, mask)

        pressure = self._as_batch_scalar(ready_pressure, actor_logits)
        load_cv = self._as_batch_scalar(provisional_load_cv, actor_logits)

        # Bounded features improve stability and avoid the gate acting as an
        # accidental magnitude amplifier.
        gate_features = torch.stack(
            [
                a_ent,
                a_margin,
                c_ent,
                torch.tanh(2.0 * js),
                torch.tanh(pressure),
                torch.tanh(load_cv),
            ],
            dim=-1,
        )

        raw_gate = torch.sigmoid(self.gate_net(gate_features).squeeze(-1))
        gate = self.gate_min + (self.gate_max - self.gate_min) * raw_gate

        # Coordinator can truly take over when needed, but cannot eliminate
        # the GAT intention path entirely because gate_max < 1.
        fused = (1.0 - gate.unsqueeze(-1)) * actor_z + gate.unsqueeze(-1) * coord_z
        fused = torch.where(mask, fused, torch.full_like(fused, _NEG))

        diag = None
        if return_diagnostics:
            with torch.no_grad():
                # Compute feasible-only row std explicitly; ``torch.nanstd``
                # is unavailable in some older torch builds.
                # feasible-only row std explicitly then average.
                m = mask.to(actor_logits.dtype)
                n = m.sum(-1).clamp_min(1.0)
                amean = (torch.where(mask, actor_logits, torch.zeros_like(actor_logits)) * m).sum(-1) / n
                cmean = (torch.where(mask, coordinator_logits, torch.zeros_like(coordinator_logits)) * m).sum(-1) / n
                avar = (((actor_logits - amean.unsqueeze(-1)) ** 2) * m).sum(-1) / n
                cvar = (((coordinator_logits - cmean.unsqueeze(-1)) ** 2) * m).sum(-1) / n

                a_top = torch.where(mask, actor_gate_logits, torch.full_like(actor_gate_logits, _NEG)).argmax(-1)
                c_top = torch.where(mask, coord_gate_logits, torch.full_like(coord_gate_logits, _NEG)).argmax(-1)
                diag = FusionDiagnostics(
                    gate_mean=float(gate.mean().item()),
                    actor_entropy=float(a_ent.mean().item()),
                    coord_entropy=float(c_ent.mean().item()),
                    disagreement_js=float(js.mean().item()),
                    actor_coord_top1_disagree=float((a_top != c_top).float().mean().item()),
                    actor_logit_std=float(torch.sqrt(avar + _EPS).mean().item()),
                    coord_logit_std=float(torch.sqrt(cvar + _EPS).mean().item()),
                )

        return fused, gate, diag


@torch.no_grad()
def cloud_audit(
    actor_logits: torch.Tensor,
    coordinator_logits: torch.Tensor,
    final_logits: torch.Tensor,
    feasible_mask: torch.Tensor,
    final_actions: Optional[torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Return diagnostics that directly identify where cloud is suppressed.

    Assumes action layout:
        0 = local
        1..M = edge
        M+1 = cloud
    so cloud is the last action.
    """
    mask = feasible_mask.bool()
    cloud = actor_logits.shape[-1] - 1

    actor_safe = torch.where(mask, actor_logits, torch.full_like(actor_logits, _NEG))
    coord_safe = torch.where(mask, coordinator_logits, torch.full_like(coordinator_logits, _NEG))
    final_safe = torch.where(mask, final_logits, torch.full_like(final_logits, _NEG))

    out = {
        "cloud_available_ratio": float(mask[..., cloud].float().mean().item()),
        "actor_cloud_top1_ratio": float((actor_safe.argmax(-1) == cloud).float().mean().item()),
        "coordinator_cloud_top1_ratio": float((coord_safe.argmax(-1) == cloud).float().mean().item()),
        "final_cloud_top1_ratio": float((final_safe.argmax(-1) == cloud).float().mean().item()),
        "actor_coord_override_ratio": float(
            (actor_safe.argmax(-1) != final_safe.argmax(-1)).float().mean().item()
        ),
    }
    if final_actions is not None:
        out["final_cloud_action_ratio"] = float((final_actions == cloud).float().mean().item())
    if gate is not None:
        out["v3_gate_mean"] = float(gate.float().mean().item())
    return out
