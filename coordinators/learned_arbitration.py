"""Learned hierarchical Intention-Arbitration coordinator.
Full-v2 adds a sequential joint-arbitration path while preserving the original
conflict-only learned IA as a switchable ablation.  The actor still samples one
intention per ready task.  The coordinator then processes the *entire* ready set
in a deterministic DAG-aware order and refines each intention conditioned on
provisional assignments already made in the same decision epoch.

Full‑v3 add: AdaptivePriorFusion scale‑balanced adaptive fusion.
Set ia.fusion_mode: adaptive_scale_balanced to activate Full‑v3.
"""
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical
from envs.featurizer import F_CAND, GraphObs
from models.policies import GraphPolicy, _graph_tensors
from models.torch_utils import mlp
from .arbitration import ArbitrationStats, LOCAL, cloud_action, edge_of, is_edge
# ===== Full‑v3 import =====
from coordinators.full_v3_adaptive_fusion import (
    AdaptivePriorFusion,
    cloud_audit,
    FusionDiagnostics,
)


@dataclass
class LearnedIAConfig:
    enabled: bool = True
    # Full-v2 switches.  They default to the strengthened coordinator requested
    # for the new experiment.  Set joint_arbitration=false for the historical
    # conflict-only learned-IA ablation.
    joint_arbitration: bool = True
    joint_all_ready: bool = True
    use_candidate_features: bool = True
    use_provisional_load: bool = True
    temperature_start: float = 1.0
    temperature_end: float = 0.35
    anneal_frac: float = 0.8
    anneal_iters: int = 64
    # The actor remains the prior; the learned coordinator is a residual.
    prior_weight_start: float = 1.00
    prior_weight_end: float = 0.75
    residual_scale_start: float = 0.25
    residual_scale_end: float = 0.75
    # Fixed structural anchor for the sampled decentralized intention.  This
    # keeps the latent actor intention causally connected to the executed action
    # even though Full-v2 is allowed to refine every ready task.
    intention_anchor: float = 0.75
    detach_backbone: bool = True
    # armS/armT: width / depth of the arbitration score head. 0 => hidden
    score_hidden: int = 0
    score_layers: int = 2

    # ----- makespan-aware ordering (Full-v4-MS) -----
    # When enabled, the sequential arbitration processes the ready tasks of the
    # application with the largest unfinished work first, so scarce per-epoch
    # admission capacity is offered to the app that currently dominates the
    # makespan.  Task-level ordering inside an application is unchanged.
    makespan_aware: bool = False

    # ----- learned arbitration ordering (Full-v5-ORD) -----
    # When enabled, the sequential order is a *sampled permutation* produced by
    # a pointer head over ready-task contexts, and its Plackett-Luce
    # log-likelihood enters the PPO objective.  This is the mechanism DTODRL's
    # Node Head uses for "which node next".  `_joint_order` is a fixed
    # heuristic whose key never touches the loss, and Full-v4-MS only swapped
    # one fixed key (slack -> app-behindness) for another, which is why it
    # could not move the objective.  Here the order itself is optimised.
    learned_order: bool = False
    # Deadline-aware tie-break (armX): within the same slack level, process
    # tasks of the application with the least remaining deadline margin
    # first.  Pure ordering change; no parameters, no features.
    ddl_aware_order: bool = False
    # armX: inject the owning app's device-queue pressure into the LOCAL
    # occupancy channel of the pair features (injection only, no new inputs).
    use_local_pressure: bool = False

    # ----- Full‑v3 config fields -----
    fusion_mode: str = "fixed_scale"
    fusion_gate_hidden: int = 32
    fusion_gate_init: float = 0.50
    fusion_gate_min: float = 0.05
    fusion_gate_max: float = 0.95
    fusion_detach_actor_for_gate: bool = True
    fusion_logit_z_clip: float = 6.0

    @classmethod
    def from_cfg(cls, cfg: dict, **ov):
        ia = cfg.get("ia", {})
        detach = ia.get(
            "detach_backbone_for_coordinator",
            ia.get("detach_backbone", True),
        )
        kw = dict(
            enabled=bool(ia.get("enabled", True)),
            joint_arbitration=bool(ia.get("joint_arbitration", True)),
            joint_all_ready=bool(ia.get("joint_all_ready", True)),
            use_candidate_features=bool(ia.get("use_candidate_features", True)),
            use_provisional_load=bool(ia.get("use_provisional_load", True)),
            temperature_start=float(ia.get("temperature_start", 1.0)),
            temperature_end=float(ia.get("temperature_end", 0.35)),
            anneal_frac=float(ia.get("anneal_frac", 0.8)),
            anneal_iters=int(ia.get("anneal_iters", 64)),
            prior_weight_start=float(ia.get("prior_weight_start", 1.00)),
            prior_weight_end=float(ia.get("prior_weight_end", 0.75)),
            residual_scale_start=float(ia.get("residual_scale_start", 0.25)),
            residual_scale_end=float(ia.get("residual_scale_end", 0.75)),
            intention_anchor=float(ia.get("intention_anchor", 0.75)),
            detach_backbone=bool(detach),
            score_hidden=int(ia.get("score_hidden", 0)),
            score_layers=int(ia.get("score_layers", 2)),
            makespan_aware=bool(ia.get("makespan_aware", False)),
            learned_order=bool(ia.get("learned_order", False)),
            ddl_aware_order=bool(ia.get("ddl_aware_order", False)),
            use_local_pressure=bool(ia.get("use_local_pressure", False)),
            # v3
            fusion_mode=str(ia.get("fusion_mode", "fixed_scale")),
            fusion_gate_hidden=int(ia.get("fusion_gate_hidden", 32)),
            fusion_gate_init=float(ia.get("fusion_gate_init", 0.50)),
            fusion_gate_min=float(ia.get("fusion_gate_min", 0.05)),
            fusion_gate_max=float(ia.get("fusion_gate_max", 0.95)),
            fusion_detach_actor_for_gate=bool(ia.get("fusion_detach_actor_for_gate", True)),
            fusion_logit_z_clip=float(ia.get("fusion_logit_z_clip", 6.0)),
        )
        kw.update(ov)
        return cls(**kw)


class LearnedIntentionArbitrationCoordinator(nn.Module):
    name = "learned_ia"
    def __init__(self, policy: GraphPolicy, cfg: dict, seed: int = 0, **ov):
        super().__init__()
        if not isinstance(policy, GraphPolicy):
            raise TypeError("learned IA currently requires the GraphPolicy backbone")
        self.policy = policy
        self.ia = LearnedIAConfig.from_cfg(cfg, **ov)
        hidden = policy.net.hidden
        self.local_resource = nn.Parameter(torch.zeros(hidden))
        # Keep the historical head shape unchanged.  Full-v2 injects provisional
        # state into the existing candidate-feature channels instead of adding
        # new network inputs, so old learned-IA checkpoints remain loadable.
        _sh = int(self.ia.score_hidden) or int(hidden)
        _sl = max(1, int(self.ia.score_layers))
        self.score_head = mlp([4 * hidden + F_CAND] + [_sh] * _sl + [1])
        # Full-v5-ORD pointer head.  Built only when requested so historical
        # checkpoints stay loadable without new keys.
        self.order_head = (
            mlp([3 * hidden, hidden, 1]) if self.ia.learned_order else None
        )
        self.temperature = self.ia.temperature_start
        self.prior_weight = self.ia.prior_weight_start
        self.residual_scale = self.ia.residual_scale_start
        self.device = "cpu"
        self._rng = np.random.default_rng(seed)
        self.last_stats = None
        self.last_coord_record = None

        # ========== Full‑v3 AdaptivePriorFusion init ==========
        self.v3_fusion: Optional[AdaptivePriorFusion] = None
        if self.ia.fusion_mode == "adaptive_scale_balanced":
            self.v3_fusion = AdaptivePriorFusion(
                hidden=self.ia.fusion_gate_hidden,
                gate_init=self.ia.fusion_gate_init,
                gate_min=self.ia.fusion_gate_min,
                gate_max=self.ia.fusion_gate_max,
                detach_actor_for_gate=self.ia.fusion_detach_actor_for_gate,
                z_clip=self.ia.fusion_logit_z_clip,
            )
        # store diagnostics for logging
        self.last_fusion_diag: Optional[Dict[str, float]] = None
        self.last_cloud_audit: Optional[Dict[str, float]] = None

    # ------------------------------------------------------------------
    # schedules / wrappers
    def _set_schedule_fraction(self, x: float):
        x = min(max(float(x), 0.0), 1.0)
        self.temperature = (
            self.ia.temperature_start
            + x * (self.ia.temperature_end - self.ia.temperature_start)
        )
        self.prior_weight = (
            self.ia.prior_weight_start
            + x * (self.ia.prior_weight_end - self.ia.prior_weight_start)
        )
        self.residual_scale = (
            self.ia.residual_scale_start
            + x * (self.ia.residual_scale_end - self.ia.residual_scale_start)
        )

    def set_iteration(self, iteration: int):
        """Absolute-step schedule, independent of requested total_iters."""
        if self.ia.anneal_iters > 0:
            x = max(int(iteration) - 1, 0) / max(self.ia.anneal_iters, 1)
            self._set_schedule_fraction(x)

    def set_progress(self, frac: float):
        # Backward compatibility for configs without ia.anneal_iters.
        if hasattr(self.policy, "set_progress"):
            self.policy.set_progress(frac)
        if self.ia.anneal_frac <= 0:
            self._set_schedule_fraction(1.0)
            return
        self._set_schedule_fraction(frac / self.ia.anneal_frac)

    def to_device(self, device):
        self.device = device
        self.policy.to_device(device)
        return self.to(device)

    def evaluate(self, obs: GraphObs, actions: torch.Tensor):
        # Actor PPO is still defined on the sampled decentralized intentions.
        return self.policy.evaluate(obs, actions)

    def coordinator_parameters(self):
        # Disjoint from wrapped actor/backbone parameters: trainer can keep a
        # dedicated coordinator learning-rate schedule.
        params = list(self.score_head.parameters()) + [self.local_resource]
        if self.order_head is not None:
            params += list(self.order_head.parameters())
        # Full‑v3: add fusion gate parameters
        if self.v3_fusion is not None:
            params += list(self.v3_fusion.parameters())
        return params

    # ------------------------------------------------------------------
    # shared score construction
    def _encoded_pair_context(self, obs: GraphObs, behavior_context=None):
        """Return coordinator pair context with actor-side behavior features frozen.

        During rollout we snapshot the actor-derived task/resource embeddings and
        actor logits.  PPO replay can then change coordinator parameters without
        silently changing its input distribution because the wrapped actor/GAT was
        updated earlier in the same PPO iteration.  ``local_resource`` is *not*
        frozen because it is a coordinator parameter and must remain trainable.
        """
        t = _graph_tensors(obs, self.device)

        if behavior_context is not None:
            task_ctx = torch.as_tensor(
                behavior_context["task_ctx"], device=self.device, dtype=t["node_feat"].dtype
            )
            nonlocal_resources = torch.as_tensor(
                behavior_context["nonlocal_resources"],
                device=self.device, dtype=t["node_feat"].dtype,
            )
            actor_logits = torch.as_tensor(
                behavior_context["actor_logits"],
                device=self.device, dtype=t["node_feat"].dtype,
            )
            resources = torch.cat([
                self.local_resource.unsqueeze(0),
                nonlocal_resources,
            ], dim=0)
            return dict(
                t=t, task_ctx=task_ctx, resources=resources,
                actor_logits=actor_logits.detach(),
            )

        h, z, edge_emb, cloud_emb, c_n = self.policy.net.encode(t)
        # Coordinator gradients are intentionally isolated from the actor/GAT.
        # local_resource remains trainable because it belongs to coordinator.
        if self.ia.detach_backbone:
            h = h.detach()
            z = z.detach()
            edge_emb = edge_emb.detach()
            cloud_emb = cloud_emb.detach()
            c_n = c_n.detach()
        ready = t["ready_idx"]
        R = ready.numel()
        M = edge_emb.size(0)
        if R == 0:
            return dict(
                t=t,
                task_ctx=h.new_zeros((0, 3 * self.policy.net.hidden)),
                resources=h.new_zeros((M + 2, self.policy.net.hidden)),
                actor_logits=h.new_zeros((0, M + 2)),
            )
        hr = h.index_select(0, ready)
        zr = z.index_select(0, ready)
        cn = c_n.unsqueeze(0).expand(R, -1)
        task_ctx = torch.cat([hr, zr, cn], dim=-1)  # [R, 3h]
        resources = torch.cat([
            self.local_resource.unsqueeze(0),
            edge_emb,
            cloud_emb.unsqueeze(0),
        ], dim=0)                                  # [A, h]
        # Actor logits are a numerical prior for coordinator decisions.  Detach
        # them so coordinator PPO cannot backpropagate into actor/GAT parameters.
        actor_logits = self.policy.net.policy_logits(
            h, z, edge_emb, cloud_emb, c_n,
            t["ready_idx"], t["ready_mask"], t["candidate_feat"],
        ).detach()
        return dict(t=t, task_ctx=task_ctx, resources=resources,
                    actor_logits=actor_logits)

    @staticmethod
    def _behavior_context_snapshot(ctx: dict) -> dict:
        """CPU snapshot of actor-derived coordinator inputs for PPO replay."""
        return {
            "task_ctx": ctx["task_ctx"].detach().cpu(),
            # Exclude LOCAL: index 0 is the trainable coordinator local_resource.
            "nonlocal_resources": ctx["resources"][1:].detach().cpu(),
            "actor_logits": ctx["actor_logits"].detach().cpu(),
        }

    def _score_matrix(self, obs: GraphObs) -> torch.Tensor:
        """Historical static learned-IA score matrix (conflict-only path)."""
        ctx = self._encoded_pair_context(obs)
        t = ctx["t"]
        task_ctx = ctx["task_ctx"]
        resources = ctx["resources"]
        R = task_ctx.size(0)
        A = resources.size(0)
        if R == 0:
            return resources.new_zeros((0, A))
        task_x = task_ctx.unsqueeze(1).expand(R, A, -1)
        res_x = resources.unsqueeze(0).expand(R, A, -1)
        cand = t["candidate_feat"]
        pair = torch.cat([task_x, res_x, cand], dim=-1)
        residual = torch.tanh(self.score_head(pair).squeeze(-1))
        # Preserve the original conflict-only stabilising prior exactly.
        nf = t["node_feat"].index_select(0, t["ready_idx"])
        crit = nf[:, 3]
        slack = nf[:, 5]
        urgency = crit + torch.relu(-slack)
        est_cost = cand[:, :, 3] + 0.35 * cand[:, :, 4] + 0.25 * cand[:, :, 6]
        locality = cand[:, :, 5]
        prior = urgency.unsqueeze(1) - est_cost + 0.20 * locality
        return self.prior_weight * prior + self.residual_scale * residual

    # ------------------------------------------------------------------
    # Full-v2 sequential joint arbitration
    def _app_behindness(self, obs: GraphObs) -> Dict[int, float]:
        """Total unfinished normalized compute work per application.

        Cheap makespan proxy: the app with the largest outstanding work at a
        decision epoch is the one dominating the current makespan estimate.
        Uses only observation arrays (normalized cycles column + finished
        indicator), so no environment internals are required.
        """
        out: Dict[int, float] = {}
        nf = obs.node_feat
        finished = nf[:, 9] > 0.5
        for i in range(nf.shape[0]):
            if finished[i]:
                continue
            a = int(obs.app_id[i])
            out[a] = out.get(a, 0.0) + float(nf[i, 0])
        return out

    def _app_deadline_margin(self, obs: GraphObs) -> Dict[int, float]:
        """Normalized remaining deadline margin per application.

        Observation-only: the margin of an application is the minimum task
        slack (node_feat column 5, already normalized by ref_time) over its
        unfinished tasks -- the tightest task sets the app's urgency.
        """
        out: Dict[int, float] = {}
        nf = obs.node_feat
        finished = nf[:, 9] > 0.5
        for i in range(nf.shape[0]):
            if finished[i]:
                continue
            aid = int(obs.app_id[i])
            s = float(nf[i, 5])
            if aid not in out or s < out[aid]:
                out[aid] = s
        return out

    # ------------------------------------------------------------------
    # Full-v5-ORD: learned sequential ordering
    def _order_logits(self, obs: GraphObs, ctx: dict):
        """Pointer score for every ready row, or None when disabled."""
        if self.order_head is None:
            return None
        task_ctx = ctx.get("task_ctx")
        if task_ctx is None or int(task_ctx.size(0)) == 0:
            return None
        return self.order_head(task_ctx).squeeze(-1)          # [R]

    def _sample_order(self, logits, greedy: bool):
        """Plackett-Luce permutation sampling without replacement.

        Returns ``(order, logp)`` where ``order`` is a list of ready-row
        indices and ``logp`` is the sum of the conditional categorical
        log-probabilities of the sampled picks.  ``greedy=True`` makes the
        permutation deterministic (argmax at every step) and reports 0.0, so
        evaluation stays reproducible and identical in spirit to the previous
        argmax policy.
        """
        R = int(logits.size(0))
        remaining = torch.arange(R, device=logits.device)
        order, lnp = [], logits.sum() * 0.0
        while remaining.numel():
            dist = Categorical(logits=logits.index_select(0, remaining))
            if greedy:
                k = int(dist.probs.argmax().item())
            else:
                k = int(dist.sample().item())
                lnp = lnp + dist.log_prob(
                    torch.as_tensor(k, device=logits.device))
            picked = int(remaining[k].item())
            order.append(picked)
            remaining = remaining[remaining != picked]
        return order, lnp

    def _perm_logp(self, logits, order):
        """Log-likelihood of a recorded permutation under current parameters."""
        total = logits.sum() * 0.0
        remaining = list(range(int(logits.size(0))))
        for picked in order:
            picked = int(picked)
            if picked not in remaining:
                break
            idx = torch.as_tensor(remaining, device=logits.device)
            dist = Categorical(logits=logits.index_select(0, idx))
            k = remaining.index(picked)
            total = total + dist.log_prob(
                torch.as_tensor(k, device=logits.device))
            remaining.pop(k)
        return total

    def _decide_order(self, obs: GraphObs, ctx: dict, greedy: bool):
        """Return ``(order, logp)``.  Falls back to the fixed heuristic."""
        if self.order_head is None:
            return self._joint_order(obs), 0.0
        logits = self._order_logits(obs, ctx)
        if logits is None or int(logits.size(0)) <= 1:
            return self._joint_order(obs), 0.0
        order, lnp = self._sample_order(logits, greedy)
        return order, float(lnp.item())

    def _joint_order(self, obs: GraphObs) -> List[int]:
        """Deterministic DAG-aware ready-task order.

        Default (makespan_aware=False): smaller slack first, then larger
        criticality, then stable task id.  Ordering is deliberately
        non-parametric so PPO only needs the resource assignment likelihood.

        makespan_aware=True (Full-v4-MS): ready tasks are grouped by
        application and processed most-behind-app first (largest unfinished
        work); the historical task-level ordering is preserved inside each
        application.  Capacity-conflict resolution therefore favors the
        application that currently dominates the makespan.
        """
        R = len(obs.ready_idx)
        if R == 0:
            return []
        nf = obs.node_feat[obs.ready_idx]
        if self.ia.makespan_aware:
            behind = self._app_behindness(obs)
            return sorted(
                range(R),
                key=lambda r: (
                    -behind.get(self._app_key(obs, r), 0.0),
                    float(nf[r, 5]),
                    -float(nf[r, 3]),
                    int(obs.ready_tids[r]),
                ),
            )
        if self.ia.ddl_aware_order:
            # armX tie-break: app remaining margin (deadline - t - app
            # critical path over unfinished tasks) ascending, then the
            # historical task-level keys.
            margin = self._app_deadline_margin(obs)
            return sorted(
                range(R),
                key=lambda r: (
                    float(nf[r, 5]),
                    margin.get(self._app_key(obs, r), 0.0),
                    -float(nf[r, 3]),
                    int(obs.ready_tids[r]),
                ),
            )
        return sorted(
            range(R),
            key=lambda r: (
                float(nf[r, 5]),
                -float(nf[r, 3]),
                int(obs.ready_tids[r]),
            ),
        )

    def _new_provisional_state(self, obs: GraphObs) -> dict:
        M = int(obs.server_feat.shape[0])
        A = M + 2
        cloud_slots = getattr(obs, "cloud_free_slots", None)
        cloud_remaining = (
            None if cloud_slots is None else max(0, int(cloud_slots))
        )
        return dict(
            edge_remaining=np.maximum(
                np.asarray(obs.free_slots, dtype=np.int64).copy(), 0
            ),
            cloud_remaining=cloud_remaining,
            edge_initial=np.maximum(
                np.asarray(obs.free_slots, dtype=np.int64).copy(), 0
            ),
            cloud_initial=cloud_remaining,
            shared_count=np.zeros(A, dtype=np.float32),
            shared_load=np.zeros(A, dtype=np.float32),
            local_count={},
            local_load={},
        )

    def _app_key(self, obs: GraphObs, row: int) -> int:
        node_idx = int(obs.ready_idx[row])
        return int(obs.app_id[node_idx])

    def _dynamic_candidate(self, obs: GraphObs, ctx: dict, row: int,
                           state: dict) -> torch.Tensor:
        """Inject provisional same‑epoch load into the existing 7‑D features.
        We do not enlarge F_CAND.  Added provisional execution work is treated as
        extra queue‑wait in normalized units, and provisional assignment count
        increases the occupancy channel.  This is intentionally conservative and
        keeps model/checkpoint shapes unchanged.
        """
        base = ctx["t"]["candidate_feat"][row]
        if self.ia.use_candidate_features:
            cand = base.clone()
        else:
            cand = torch.zeros_like(base)
        if not self.ia.use_provisional_load:
            return cand
        M = int(obs.server_feat.shape[0])
        CLOUD = cloud_action(M)
        A = M + 2
        wait_bump = np.zeros(A, dtype=np.float32)
        occ_bump = np.zeros(A, dtype=np.float32)
        app = self._app_key(obs, row)
        wait_bump[LOCAL] = float(state["local_load"].get(app, 0.0))
        local_count = float(state["local_count"].get(app, 0.0))
        # There is no hard local admission cap; normalize by ready‑set size.
        occ_bump[LOCAL] = local_count / max(len(obs.ready_idx), 1)
        if self.ia.use_local_pressure and getattr(obs, "cand_local_press", None) is not None:
            # Owning app's standing device-queue pressure: queued+running
            # local tasks of this app over the app's task count.  Makes the
            # LOCAL candidate's occupancy channel reflect the standing local
            # backlog, not just this epoch's provisional assignments.
            lp = float(obs.cand_local_press[row, 0])
            occ_bump[LOCAL] = float(np.clip(occ_bump[LOCAL] + lp, 0.0, 3.0))
        for m in range(M):
            a = m + 1
            wait_bump[a] = float(state["shared_load"][a])
            cap0 = max(int(state["edge_initial"][m]), 1)
            occ_bump[a] = float(state["shared_count"][a]) / cap0
        wait_bump[CLOUD] = float(state["shared_load"][CLOUD])
        if state["cloud_initial"] is None:
            occ_bump[CLOUD] = float(state["shared_count"][CLOUD]) / max(
                len(obs.ready_idx), 1
            )
        else:
            occ_bump[CLOUD] = float(state["shared_count"][CLOUD]) / max(
                int(state["cloud_initial"]), 1
            )
        wait_t = torch.as_tensor(wait_bump, device=cand.device, dtype=cand.dtype)
        occ_t = torch.as_tensor(occ_bump, device=cand.device, dtype=cand.dtype)
        # Channels: [comm, wait, exec, total, energy, locality, occupancy].
        cand[:, 1] = torch.clamp(cand[:, 1] + wait_t, 0.0, 8.0)
        cand[:, 3] = torch.clamp(cand[:, 3] + wait_t, 0.0, 10.0)
        cand[:, 6] = torch.clamp(cand[:, 6] + occ_t, 0.0, 3.0)
        return cand

    def _joint_row_scores(self, obs: GraphObs, ctx: dict, row: int,
                          intended_action: int, state: dict):
        """
        Return scores(logits). If v3 fusion enabled, returns fused logits,
        also returns extra diagnostic info (gate, diag, actor_row, coord_row, feasible_mask).
        Return: scores, v3_meta
            v3_meta = None when v3 disabled
            v3_meta = dict(gate, diag, actor_row, coord_row, feasible_mask) when v3 enabled
        """
        resources = ctx["resources"]
        A = resources.size(0)
        task_x = ctx["task_ctx"][row].unsqueeze(0).expand(A, -1)
        cand = self._dynamic_candidate(obs, ctx, row, state)
        pair = torch.cat([task_x, resources, cand], dim=-1)
        residual = torch.tanh(self.score_head(pair).squeeze(-1))
        actor_prior = ctx["actor_logits"][row]

        # --- Full‑v3 adaptive fusion branch ---
        if self.v3_fusion is not None:
            # feasible mask for this row
            feasible_mask = ctx["t"]["ready_mask"][row].bool()
            # Ready-set pressure must vary with the state.  The previous
            # R / max(R, 1) expression was identically 1 for every non-empty
            # ready set.  Normalize by the number of DAG tasks represented in
            # the observation instead.
            R = len(obs.ready_idx)
            num_tasks = int(obs.node_feat.shape[0])
            ready_pressure = float(R) / max(num_tasks, 1)

            # Compare only genuinely shared resources (edges + cloud).  LOCAL
            # has per-application queues stored in local_load; shared_load[0] is
            # only a permanent zero placeholder and would inflate the CV.
            loads = np.asarray(state["shared_load"][1:], dtype=np.float32)
            mean_load = float(loads.mean()) if loads.size else 0.0
            if loads.size == 0 or mean_load <= 1e-6 or float(loads.std()) < 1e-6:
                provisional_load_cv = 0.0
            else:
                provisional_load_cv = float(loads.std() / (mean_load + 1e-6))

            fused_logits, gate_row, diag = self.v3_fusion(
                actor_prior.unsqueeze(0),
                residual.unsqueeze(0),
                feasible_mask.unsqueeze(0),
                ready_pressure=torch.as_tensor(ready_pressure, device=actor_prior.device),
                provisional_load_cv=torch.as_tensor(provisional_load_cv, device=actor_prior.device),
                return_diagnostics=True,
            )
            scores = fused_logits.squeeze(0)
            # intention anchor still apply after fusion (keep original mechanism)
            if 0 <= int(intended_action) < A:
                anchor = torch.zeros_like(scores)
                anchor[int(intended_action)] = float(self.ia.intention_anchor)
                scores = scores + anchor

            v3_meta = dict(
                gate=gate_row.squeeze(0),
                diag=diag,
                actor_row=actor_prior,
                coord_row=residual,
                feasible_mask=feasible_mask,
                ready_pressure=float(ready_pressure),
                provisional_load_cv=float(provisional_load_cv),
            )
            return scores, v3_meta
        else:
            # Original Full‑v2 fixed‑scale fusion
            scores = self.prior_weight * actor_prior + self.residual_scale * residual
            if 0 <= int(intended_action) < A:
                anchor = torch.zeros_like(scores)
                anchor[int(intended_action)] = float(self.ia.intention_anchor)
                scores = scores + anchor
            return scores, None

    def _feasible_actions(self, obs: GraphObs, row: int, state: dict) -> List[int]:
        M = int(obs.server_feat.shape[0])
        CLOUD = cloud_action(M)
        actions = []
        for a in range(M + 2):
            if not bool(obs.ready_mask[row, a]):
                continue
            if is_edge(a, M) and state["edge_remaining"][edge_of(a)] <= 0:
                continue
            if (a == CLOUD and state["cloud_remaining"] is not None
                    and state["cloud_remaining"] <= 0):
                continue
            actions.append(int(a))
        if not actions:
            # Environment guarantees local feasibility.  Retain this terminal
            # guard for numerical/legacy observations.
            actions = [LOCAL]
        return actions

    def _update_provisional(self, obs: GraphObs, ctx: dict, row: int,
                            action: int, state: dict) -> None:
        M = int(obs.server_feat.shape[0])
        CLOUD = cloud_action(M)
        a = int(action)
        # Use normalized execution time as provisional queued workload.
        exec_work = float(ctx["t"]["candidate_feat"][row, a, 2].detach().item())
        if a == LOCAL:
            app = self._app_key(obs, row)
            state["local_count"][app] = float(
                state["local_count"].get(app, 0.0) + 1.0
            )
            state["local_load"][app] = float(
                state["local_load"].get(app, 0.0) + exec_work
            )
            return
        state["shared_count"][a] += 1.0
        state["shared_load"][a] += exec_work
        if is_edge(a, M):
            state["edge_remaining"][edge_of(a)] -= 1
        elif a == CLOUD and state["cloud_remaining"] is not None:
            state["cloud_remaining"] -= 1

    def _sample_action(self, action_scores: torch.Tensor, actions: List[int],
                       greedy: bool):
        vals = torch.stack([action_scores[a] for a in actions])
        vals = vals / max(self.temperature, 1e-6)
        if greedy or len(actions) == 1:
            pos = int(vals.argmax().item()) if len(actions) > 1 else 0
            return pos, 0.0
        probs = torch.softmax(vals, dim=0).detach().cpu().numpy()
        pos = int(self._rng.choice(len(actions), p=probs))
        logp = float(np.log(max(float(probs[pos]), 1e-12)))
        return pos, logp

    def _joint_arbitrate(self, obs: GraphObs, intentions_t: torch.Tensor,
                         greedy: bool):
        intended = intentions_t.detach().cpu().numpy().astype(int)
        R = len(intended)
        M = int(obs.server_feat.shape[0])
        CLOUD = cloud_action(M)
        executed = np.full(R, LOCAL, dtype=int)
        state = self._new_provisional_state(obs)
        ctx = self._encoded_pair_context(obs)
        order, order_logp = self._decide_order(obs, ctx, greedy)
        st = ArbitrationStats(n_ready=R)
        st.n_intended_edge = int(sum(is_edge(int(a), M) for a in intended))
        st.n_intended_cloud = int(np.sum(intended == CLOUD))
        decisions = []
        old_logp = order_logp

        # reset per‑step fusion diagnostics
        self.last_fusion_diag = None
        self.last_cloud_audit = None
        collect_audit_inputs = []

        for row in order:
            intended_a = int(intended[row])
            # Count a true capacity conflict only when the sampled intention has
            # become unavailable because earlier same‑epoch assignments consumed
            # the shared admission budget.
            intended_blocked = False
            if is_edge(intended_a, M):
                intended_blocked = (
                    state["edge_remaining"][edge_of(intended_a)] <= 0
                )
            elif intended_a == CLOUD and state["cloud_remaining"] is not None:
                intended_blocked = state["cloud_remaining"] <= 0
            if intended_blocked:
                st.n_overflow += 1
            actions = self._feasible_actions(obs, row, state)
            scores, v3_meta = self._joint_row_scores(obs, ctx, row, intended_a, state)
            pos, lp = self._sample_action(scores, actions, greedy)
            choice = int(actions[pos])
            old_logp += lp
            executed[row] = choice
            # Store every sequential step, including deterministic one‑action
            # steps, because their chosen action changes provisional state used
            # by later stochastic decisions during PPO replay.
            decisions.append(dict(
                row=int(row),
                intended=int(intended_a),
                actions=[int(a) for a in actions],
                choice=int(pos),
            ))
            if choice != intended_a:
                if is_edge(choice, M):
                    st.n_rerouted_edge += 1
                elif choice == CLOUD:
                    st.n_rerouted_cloud += 1
                else:
                    st.n_rerouted_local += 1
            self._update_provisional(obs, ctx, row, choice, state)

            # collect v3 audit data for this row
            if v3_meta is not None:
                collect_audit_inputs.append((
                    v3_meta["actor_row"],
                    v3_meta["coord_row"],
                    scores,
                    v3_meta["feasible_mask"],
                    torch.tensor([choice], device=self.device),
                    v3_meta["gate"],
                    v3_meta["diag"],
                    v3_meta["ready_pressure"],
                    v3_meta["provisional_load_cv"],
                ))

        # Run cloud audit and expose gate diagnostics for the trainer logger.
        if len(collect_audit_inputs) > 0:
            (actor_list, coord_list, final_list, mask_list, act_list, gate_list,
             diag_list, pressure_list, load_cv_list) = zip(*collect_audit_inputs)
            b_actor = torch.stack(actor_list, dim=0)
            b_coord = torch.stack(coord_list, dim=0)
            b_final = torch.stack(final_list, dim=0)
            b_mask = torch.stack(mask_list, dim=0)
            b_acts = torch.cat(act_list, dim=0)
            b_gate = torch.stack(gate_list, dim=0).float().reshape(-1)

            self.last_cloud_audit = cloud_audit(
                b_actor, b_coord, b_final, b_mask, final_actions=b_acts, gate=b_gate
            )

            valid_diag = [d for d in diag_list if d is not None]
            if valid_diag:
                actor_safe = torch.where(
                    b_mask, b_actor, torch.full_like(b_actor, -1.0e9)
                )
                coord_safe = torch.where(
                    b_mask, b_coord, torch.full_like(b_coord, -1.0e9)
                )
                disagree = actor_safe.argmax(-1) != coord_safe.argmax(-1)
                agree = ~disagree

                def _cond_gate(mask_t):
                    if bool(mask_t.any().item()):
                        return float(b_gate[mask_t].mean().item())
                    return float("nan")

                self.last_fusion_diag = {
                    "v3_gate_mean": float(b_gate.mean().item()),
                    "v3_gate_std": float(b_gate.std(unbiased=False).item()),
                    "v3_gate_p10": float(torch.quantile(b_gate, 0.10).item()),
                    "v3_gate_p50": float(torch.quantile(b_gate, 0.50).item()),
                    "v3_gate_p90": float(torch.quantile(b_gate, 0.90).item()),
                    "v3_gate_agreement_mean": _cond_gate(agree),
                    "v3_gate_disagreement_mean": _cond_gate(disagree),
                    "v3_actor_entropy": float(np.mean([d.actor_entropy for d in valid_diag])),
                    "v3_coord_entropy": float(np.mean([d.coord_entropy for d in valid_diag])),
                    "v3_disagreement_js": float(np.mean([d.disagreement_js for d in valid_diag])),
                    "v3_actor_coord_top1_disagree": float(disagree.float().mean().item()),
                    "v3_actor_logit_std": float(np.mean([d.actor_logit_std for d in valid_diag])),
                    "v3_coord_logit_std": float(np.mean([d.coord_logit_std for d in valid_diag])),
                    "v3_ready_pressure": float(np.mean(pressure_list)),
                    "v3_provisional_load_cv": float(np.mean(load_cv_list)),
                    "v3_provisional_load_cv_max": float(np.max(load_cv_list)),
                }

        st.per_server_admitted = [
            int(np.sum(executed == m + 1)) for m in range(M)
        ]
        st.cloud_admitted = int(np.sum(executed == CLOUD))
        record = dict(
            joint=True,
            old_logp=float(old_logp),
            order=[int(r) for r in order],
            intentions=[int(a) for a in intended.tolist()],
            decisions=decisions,
            # Freeze actor-side behavior inputs so coordinator PPO ratios/KL
            # measure coordinator changes rather than actor/backbone drift.
            behavior_context=(
                self._behavior_context_snapshot(ctx)
                if self.ia.detach_backbone else None
            ),
        )
        return executed, st, record

    # ------------------------------------------------------------------
    # historical conflict‑only path (kept as ablation/backward compatibility)
    def _categorical_choice(self, refs: List[Tuple[int, int]], scores,
                            greedy: bool, decisions: list):
        vals = torch.stack([scores[i, a] for i, a in refs])
        vals = vals / max(self.temperature, 1e-6)
        if greedy:
            pos = int(vals.argmax().item())
            return pos, 0.0
        probs = torch.softmax(vals, dim=0).detach().cpu().numpy()
        pos = int(self._rng.choice(len(refs), p=probs))
        logp = float(np.log(max(float(probs[pos]), 1e-12)))
        if len(refs) > 1:
            decisions.append(dict(
                refs=[(int(i), int(a)) for i, a in refs],
                choice=pos,
            ))
        return pos, logp

    def _arbitrate_conflict_only(self, obs: GraphObs, intentions_t: torch.Tensor,
                                 scores_t: torch.Tensor, greedy: bool):
        intended = intentions_t.detach().cpu().numpy().astype(int)
        scores = scores_t.detach()
        R = len(intended)
        M = obs.server_feat.shape[0]
        CLOUD = cloud_action(M)
        edge_remaining = np.asarray(obs.free_slots, dtype=int).copy()
        cloud_remaining = int(getattr(obs, "cloud_free_slots", 1 << 30))
        executed = intended.copy()
        decisions, old_logp = [], 0.0
        overflow = []
        st = ArbitrationStats(n_ready=R)
        st.n_intended_edge = int(sum(is_edge(int(a), M) for a in intended))
        st.n_intended_cloud = int(np.sum(intended == CLOUD))
        for action in list(range(1, M + 1)) + [CLOUD]:
            cands = [i for i in range(R) if intended[i] == action]
            if not cands:
                continue
            cap = (
                int(edge_remaining[action - 1])
                if is_edge(action, M)
                else int(cloud_remaining)
            )
            cap = max(cap, 0)
            if len(cands) <= cap:
                if is_edge(action, M):
                    edge_remaining[action - 1] -= len(cands)
                else:
                    cloud_remaining -= len(cands)
                continue
            remaining_cands = list(cands)
            for _ in range(min(cap, len(remaining_cands))):
                refs = [(i, action) for i in remaining_cands]
                pos, lp = self._categorical_choice(
                    refs, scores, greedy, decisions
                )
                old_logp += lp
                remaining_cands.pop(pos)
            overflow.extend(remaining_cands)
            st.n_overflow += len(remaining_cands)
            if is_edge(action, M):
                edge_remaining[action - 1] = 0
            else:
                cloud_remaining = 0
        nf = obs.node_feat[obs.ready_idx]
        urgency = (
            nf[:, 3].astype(float)
            + np.clip(-nf[:, 5].astype(float), 0.0, None)
        )
        overflow.sort(
            key=lambda i: (float(urgency[i]), -int(i)), reverse=True
        )
        for i in overflow:
            actions = []
            for a in range(M + 2):
                if a == intended[i] or not bool(obs.ready_mask[i, a]):
                    continue
                if is_edge(a, M) and edge_remaining[edge_of(a)] <= 0:
                    continue
                if a == CLOUD and cloud_remaining <= 0:
                    continue
                actions.append(a)
            if not actions:
                actions = [LOCAL]
            refs = [(i, a) for a in actions]
            pos, lp = self._categorical_choice(
                refs, scores, greedy, decisions
            )
            old_logp += lp
            choice = actions[pos]
            executed[i] = choice
            if is_edge(choice, M):
                edge_remaining[edge_of(choice)] -= 1
                st.n_rerouted_edge += 1
            elif choice == CLOUD:
                cloud_remaining -= 1
                st.n_rerouted_cloud += 1
            else:
                st.n_rerouted_local += 1
        st.per_server_admitted = [
            int(np.sum(executed == m + 1)) for m in range(M)
        ]
        st.cloud_admitted = int(np.sum(executed == CLOUD))
        record = dict(joint=False, old_logp=float(old_logp), decisions=decisions)
        return executed, st, record

    # ------------------------------------------------------------------
    @torch.no_grad()
    def step(self, obs: GraphObs):
        logits, value = self.policy._forward(obs)
        dist = Categorical(logits=logits)
        intentions = dist.sample()
        actor_logp = dist.log_prob(intentions)
        if self.ia.joint_arbitration and self.ia.joint_all_ready:
            executed, stats, record = self._joint_arbitrate(
                obs, intentions, greedy=False
            )
        else:
            scores = self._score_matrix(obs)
            executed, stats, record = self._arbitrate_conflict_only(
                obs, intentions, scores, greedy=False
            )
        self.last_stats = stats
        self.last_coord_record = record
        actions = {
            tid: int(executed[r]) for r, tid in enumerate(obs.ready_tids)
        }
        return (
            actions,
            intentions.detach(),
            actor_logp.detach(),
            float(value.item()),
        )

    @torch.no_grad()
    def act_greedy(self, obs: GraphObs):
        logits, _ = self.policy._forward(obs)
        intentions = logits.argmax(-1)
        if self.ia.joint_arbitration and self.ia.joint_all_ready:
            executed, stats, _ = self._joint_arbitrate(
                obs, intentions, greedy=True
            )
        else:
            scores = self._score_matrix(obs)
            executed, stats, _ = self._arbitrate_conflict_only(
                obs, intentions, scores, greedy=True
            )
        self.last_stats = stats
        self.last_coord_record = None
        return {
            tid: int(executed[r]) for r, tid in enumerate(obs.ready_tids)
        }

    def evaluate_coordinator(self, obs: GraphObs, record: dict):
        """Replay coordinator categorical decisions under current parameters."""
        if record.get("joint", False):
            return self._evaluate_joint_coordinator(obs, record)
        # Historical conflict‑only replay.
        scores = self._score_matrix(obs)
        total_logp = scores.sum() * 0.0
        total_entropy = scores.sum() * 0.0
        n_decisions = 0
        for dec in record.get("decisions", []):
            refs = dec["refs"]
            if len(refs) <= 1:
                continue
            vals = torch.stack([scores[i, a] for i, a in refs])
            vals = vals / max(self.temperature, 1e-6)
            dist = Categorical(logits=vals)
            choice = torch.as_tensor(dec["choice"], device=vals.device)
            total_logp = total_logp + dist.log_prob(choice)
            total_entropy = total_entropy + dist.entropy()
            n_decisions += 1
        if n_decisions:
            total_entropy = total_entropy / n_decisions
        return total_logp, total_entropy, n_decisions

    def _evaluate_joint_coordinator(self, obs: GraphObs, record: dict):
        """Replay the sequential conditional likelihood exactly.
        Every recorded chosen action is applied to a fresh provisional state
        before scoring the next row, matching rollout‑time autoregressive
        conditioning without calling env.step() inside the decision epoch.
        """
        ctx = self._encoded_pair_context(
            obs, behavior_context=record.get("behavior_context")
        )
        state = self._new_provisional_state(obs)
        zero = ctx["actor_logits"].sum() * 0.0
        total_logp = zero
        total_entropy = zero
        n_decisions = 0
        # Full-v5-ORD: the recorded permutation carries its own
        # Plackett-Luce likelihood, replayed under current parameters so the
        # PPO ratio covers the ordering head as well as the assignment heads.
        if self.order_head is not None and record.get("order"):
            _ol = self._order_logits(obs, ctx)
            if _ol is not None and int(_ol.size(0)) == len(record["order"]):
                total_logp = total_logp + self._perm_logp(_ol, record["order"])
        for dec in record.get("decisions", []):
            row = int(dec["row"])
            intended = int(dec["intended"])
            actions = [int(a) for a in dec["actions"]]
            choice_pos = int(dec["choice"])
            scores, _ = self._joint_row_scores(obs, ctx, row, intended, state)
            if len(actions) > 1:
                vals = torch.stack([scores[a] for a in actions])
                vals = vals / max(self.temperature, 1e-6)
                dist = Categorical(logits=vals)
                choice = torch.as_tensor(choice_pos, device=vals.device)
                total_logp = total_logp + dist.log_prob(choice)
                total_entropy = total_entropy + dist.entropy()
                n_decisions += 1
            # Deterministic and stochastic choices both change later context.
            chosen_action = int(actions[choice_pos])
            self._update_provisional(obs, ctx, row, chosen_action, state)
        if n_decisions:
            total_entropy = total_entropy / n_decisions
        return total_logp, total_entropy, n_decisions


def build_learned_coordinator(policy: GraphPolicy, cfg: dict, seed: int = 0, **ov):
    return LearnedIntentionArbitrationCoordinator(policy, cfg, seed=seed, **ov)
