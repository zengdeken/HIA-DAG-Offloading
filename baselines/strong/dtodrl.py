"""DTODRL strong baseline (Cao et al., IEEE IoT-J 11(12):21632-21646, 2024).

Clean-room re-implementation of the DTODRL algorithm from the paper, adapted to
the unified MEC-DAG benchmark.  The paper publishes no code, so this is a
re-implementation from the published description, **not** an official
reproduction.  Cite it as an adapted re-implementation.

Method summary (paper sections III-A, IV-A/B)
---------------------------------------------
* **Unsupervised GAT pre-training** (Algorithm 1): a k-layer GAT encoder plus a
  matching decoder are trained to reconstruct node features (Feature Loss,
  Eq. 14) while pulling adjacent representations together (Structure Loss,
  Eq. 15).  Only the encoder is kept; it becomes a plug-and-play component.
* **Multi-discrete PPO** (Fig. 6/7): two heads share one state representation.
  ``Node Head`` scores *which ready node to schedule next* (dimension N, masked
  so only dependency-ready nodes are selectable).  ``Location Head`` scores
  *where it runs* (dimension M+1: local, each edge, cloud).
* **Reduction-of-EFT reward** (Eq. 22): at every step the plan prefix is
  combined with "everything else runs locally" to estimate the mean AFT; the
  reward is the decrease of that estimate relative to the previous step.
* **PPO** with GAE, clipped surrogate, two categorical heads.

Benchmark adaptation (stated in the fairness protocol)
-----------------------------------------------------
The host environment is event-driven: every decision epoch must commit an
action for *every* currently ready task simultaneously (``env.step`` asserts
exact coverage of the ready set).  DTODRL is a one-node-per-step scheduler.
The two are reconciled as follows, without weakening the method:

* Within one decision epoch the policy performs DTODRL's sequential procedure
  over the ready set: it samples a node from ``Node Head`` and a location from
  ``Location Head``, then books the chosen location's admission slot in a
  *provisional* capacity ledger (this is exactly the role DTODRL's EAT play).
  Repeating this until the ready set is exhausted yields one action per ready
  task, which is what the environment needs.
* The provisional ledger makes ``Node Head`` materially affect the outcome:
  whichever node is picked first consumes scarce admission capacity, so
  ordering still matters, exactly as in the original sequential formulation.
* DTODRL's reward is the per-step reduction of estimated AFT.  The host
  benchmark supplies an application-level weighted cost, so we train on that
  cost (same objective as every other learned baseline) and *additionally*
  log the EFT-reduction signal for fidelity reporting.

Architecture defaults follow the paper's Table II: 3 GAT layers, 16 hidden
units, 3 attention heads, MLP hidden 32, PPO lr 3e-4, 3 epochs, batch 512,
gamma 0.99, GAE lambda 0.97, clip 0.2, entropy coefficient 0.01.

Pure PyTorch: ``dgl`` is deliberately not required, since the paper's use of
dgl is an implementation detail and the server environment does not ship it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from torch.distributions import Categorical

from envs.featurizer import F_NODE, F_SRV, GraphObs

NEG_INF = -1.0e9


@dataclass(frozen=True)
class DTODRLArchitecture:
    """Paper Table II, read from the published table.

    NOTE (2026-11-16 correction): an earlier version of this file used
    gat_hidden=16 / mlp_hidden=32, misread from a low-resolution screenshot of
    Table II.  The published values are 128 and 256, i.e. 8x larger; the
    corrected values are the ones below.
    """
    gat_layers: int = 3
    gat_hidden: int = 128
    gat_heads: int = 3
    mlp_hidden: int = 256
    dropout: float = 0.0


# ----------------------------------------------------------------------
# Graph attention encoder / decoder (paper Eq. 11-15)
# ----------------------------------------------------------------------
class GraphAttentionLayer(nn.Module):
    """Single GAT layer over a dense adjacency, batch size 1.

    The benchmark observes one graph per decision epoch, so a dense N x N
    attention matrix is both simpler and faster than a sparse dgl graph.
    """

    def __init__(self, in_dim: int, out_dim: int, heads: int, dropout: float = 0.0):
        super().__init__()
        self.heads = heads
        self.out_dim = out_dim
        self.w = nn.Linear(in_dim, heads * out_dim, bias=False)
        self.a_src = nn.Parameter(torch.zeros(heads, out_dim))
        self.a_dst = nn.Parameter(torch.zeros(heads, out_dim))
        nn.init.xavier_uniform_(self.w.weight)
        nn.init.xavier_uniform_(self.a_src.unsqueeze(0))
        nn.init.xavier_uniform_(self.a_dst.unsqueeze(0))
        self.leaky = nn.LeakyReLU(0.2)
        self.dropout = dropout

    def forward(self, h: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """h: [N, in_dim]; adj: [N, N] bool, adj[i, j] = edge i->j exists."""
        N = h.size(0)
        if N == 0:
            return h.new_zeros((0, self.out_dim))
        wf = self.w(h).view(N, self.heads, self.out_dim)          # [N,H,D]
        e_src = (wf * self.a_src).sum(-1)                          # [N,H]
        e_dst = (wf * self.a_dst).sum(-1)                          # [N,H]
        scores = self.leaky(e_src.unsqueeze(1) + e_dst.unsqueeze(0))  # [N,N,H]
        scores = scores.permute(2, 0, 1)                           # [H,N,N]

        # Paper Eq. 13: masked attention over first-order neighbours.  The
        # adjacency carries self-loops (the paper's adj has all diagonal 1).
        mask = adj.unsqueeze(0).expand(self.heads, -1, -1)
        scores = scores.masked_fill(~mask, NEG_INF)
        attn = torch.softmax(scores, dim=-1)
        if self.training and self.dropout > 0:
            attn = Fn.dropout(attn, self.dropout)

        out = torch.bmm(attn, wf.permute(1, 0, 2))                 # [H,N,D]
        return out.permute(1, 0, 2).reshape(N, self.heads * self.out_dim)


class GATEncoder(nn.Module):
    """Stack of GAT layers; the paper keeps only this half after pre-training."""

    def __init__(self, in_dim: int, arch: DTODRLArchitecture):
        super().__init__()
        # Layer output width is heads*hidden, so the next layer's input must be
        # that same width (concatenated multi-head output).
        per_layer_out = arch.gat_hidden * arch.gat_heads
        dims = [in_dim] + [per_layer_out] * (arch.gat_layers - 1)
        self.layers = nn.ModuleList([
            GraphAttentionLayer(dims[i], arch.gat_hidden, arch.gat_heads,
                                arch.dropout)
            for i in range(arch.gat_layers)
        ])
        self.out_dim = per_layer_out
        self.norm = nn.LayerNorm(self.out_dim)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.layers:
            h = Fn.elu(layer(h, adj))
        return self.norm(h)


class GATDecoder(nn.Module):
    """Mirror of the encoder, used only for unsupervised pre-training."""

    def __init__(self, enc_out_dim: int, target_dim: int, arch: DTODRLArchitecture):
        super().__init__()
        per_layer_out = arch.gat_hidden * arch.gat_heads
        dims = [enc_out_dim] + [per_layer_out] * (arch.gat_layers - 1)
        self.layers = nn.ModuleList([
            GraphAttentionLayer(dims[i], arch.gat_hidden, arch.gat_heads,
                                arch.dropout)
            for i in range(arch.gat_layers)
        ])
        self.out = nn.Linear(per_layer_out, target_dim)

    def forward(self, h: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            h = Fn.elu(layer(h, adj))
        return self.out(h)


# ----------------------------------------------------------------------
# DTODRL policy
# ----------------------------------------------------------------------
class DTODRLPolicy(nn.Module):
    """Two-head (node / location) PPO actor with an unsupervised GAT encoder."""

    name = "dtodrl"

    def __init__(self, arch: DTODRLArchitecture | None = None):
        super().__init__()
        self.arch = arch or DTODRLArchitecture()
        self.device = "cpu"
        self.encoder: GATEncoder | None = None
        self.decoder: GATDecoder | None = None
        self.node_head: nn.Module | None = None
        self.loc_head: nn.Module | None = None
        self.loc_mlp: nn.Module | None = None
        self.critic: nn.Module | None = None
        self.n_actions: int | None = None

    # --- construction ------------------------------------------------
    def build(self, node_dim: int, srv_dim: int, n_actions: int,
              deadline_feat: bool = False):
        """Size the heads once the environment dimensions are known.

        deadline_feat appends the two application-slack pair features
        (identical values to HIA's candidate channels 7-8) to the location
        head input, giving the fixed-head baseline the same deadline
        information as the pair-scoring policies.
        """
        if self.n_actions is not None:
            return
        a = self.arch
        self.n_actions = int(n_actions)
        self.deadline_feat = bool(deadline_feat)
        self.encoder = GATEncoder(node_dim, a)
        self.decoder = GATDecoder(self.encoder.out_dim, node_dim, a)
        hid = a.mlp_hidden
        enc_out = self.encoder.out_dim

        # Paper Eq. 20: s_locations = MLP(o_locations), width `hid`.  The heads
        # therefore consume enc_out + hid, not the raw srv_dim.
        self.loc_mlp = nn.Sequential(
            nn.Linear(srv_dim, hid), nn.Tanh(),
            nn.Linear(hid, hid), nn.Tanh(),
        )
        # Node Head: a score per graph node (paper: dimension N, masked).
        self.node_head = nn.Sequential(
            nn.Linear(enc_out + hid, hid), nn.Tanh(),
            nn.Linear(hid, 1),
        )
        # Location Head: M+1 logits, conditioned on the selected node embedding.
        _loc_in = enc_out + hid + (2 if getattr(self, "deadline_feat", False) else 0)
        self.loc_head = nn.Sequential(
            nn.Linear(_loc_in, hid), nn.Tanh(),
            nn.Linear(hid, self.n_actions),
        )
        self.critic = nn.Sequential(
            nn.Linear(enc_out + hid, hid), nn.Tanh(),
            nn.Linear(hid, hid), nn.Tanh(),
            nn.Linear(hid, 1),
        )

    def to_device(self, device):
        self.device = device
        return self.to(device)

    # --- unsupervised GAT pre-training (paper Algorithm 1) -----------
    def pretrain_encoder(self, graphs, epochs: int = 50, lr: float = 1e-3,
                         struct_weight: float = 0.5, verbose: bool = False):
        """Train encoder+decoder with Feature Loss (Eq. 14) + Structure Loss (Eq. 15).

        ``graphs`` is a list of (node_features [N, F], adjacency [N, N] bool).
        """
        opt = torch.optim.Adam(
            list(self.encoder.parameters()) + list(self.decoder.parameters()),
            lr=lr)
        self.encoder.train(); self.decoder.train()
        history = []
        for ep in range(epochs):
            total = 0.0
            for x, adj in graphs:
                x = x.to(self.device); adj = adj.to(self.device)
                h = self.encoder(x, adj)
                recon = self.decoder(h, adj)
                feat_loss = ((x - recon) ** 2).sum()

                # Structure loss: log-sigmoid of adjacent-node dot products.
                if h.size(0) > 1:
                    sim = h @ h.t()
                    neigh = adj & ~torch.eye(adj.size(0), dtype=torch.bool,
                                             device=adj.device)
                    if neigh.any():
                        struct_loss = -Fn.logsigmoid(sim[neigh]).mean()
                    else:
                        struct_loss = h.new_zeros(())
                else:
                    struct_loss = h.new_zeros(())
                loss = feat_loss + struct_weight * struct_loss
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.encoder.parameters()) + list(self.decoder.parameters()),
                    1.0)
                opt.step()
                total += float(loss.item())
            history.append(total / max(len(graphs), 1))
            if verbose and (ep % 10 == 0 or ep == epochs - 1):
                print(f"  pretrain epoch {ep:>3d} loss={history[-1]:.5f}")
        self.encoder.eval()
        return history

    # --- tensor helpers ---------------------------------------------
    def _adjacency(self, obs: GraphObs):
        """Dense adjacency with self-loops, directed u->v for every DAG edge."""
        n = int(obs.node_feat.shape[0])
        adj = torch.zeros((n, n), dtype=torch.bool, device=self.device)
        if n:
            adj.fill_diagonal_(True)
            if obs.edge_index.shape[1]:
                dst = torch.as_tensor(obs.edge_index[0], device=self.device)
                src = torch.as_tensor(obs.edge_index[1], device=self.device)
                efeat = torch.as_tensor(obs.edge_feat, device=self.device)
                forward = (efeat[:, 1] > 0.5) if efeat.size(1) >= 2 else \
                    torch.ones(len(src), dtype=torch.bool, device=self.device)
                adj[src[forward], dst[forward]] = True
        return adj

    def _server_vector(self, obs: GraphObs) -> torch.Tensor:
        """MLP(o_locations): EAT/f per AOL, pooled to one vector."""
        srv = torch.as_tensor(obs.server_feat, dtype=torch.float32,
                              device=self.device)
        cloud = torch.as_tensor(obs.cloud_feat, dtype=torch.float32,
                                device=self.device).unsqueeze(0)
        allsrv = torch.cat([srv, cloud], dim=0) if srv.numel() else cloud
        return self.loc_mlp(allsrv).mean(dim=0)

    def _encode(self, obs: GraphObs):
        x = torch.as_tensor(obs.node_feat, dtype=torch.float32, device=self.device)
        adj = self._adjacency(obs)
        h = self.encoder(x, adj)
        s = self._server_vector(obs)
        return h, s

    def _node_logits(self, obs: GraphObs, h, s):
        """Score every node; mask to dependency-ready nodes (paper's node mask)."""
        n = h.size(0)
        if n == 0:
            return torch.zeros(0, device=self.device)
        sv = s.unsqueeze(0).expand(n, -1)
        logits = self.node_head(torch.cat([h, sv], dim=-1)).squeeze(-1)
        ready = torch.zeros(n, dtype=torch.bool, device=self.device)
        if len(obs.ready_idx):
            ready[torch.as_tensor(obs.ready_idx, device=self.device)] = True
        return logits.masked_fill(~ready, NEG_INF)

    def _value(self, h, s):
        if h.size(0) == 0:
            return torch.zeros((), device=self.device)
        pooled = h.mean(dim=0)
        return self.critic(torch.cat([pooled, s], dim=-1)).squeeze(-1)

    # --- sequential decode within one decision epoch ------------------
    def _decode_epoch(self, obs: GraphObs, teacher: Dict[int, int] | None,
                      greedy: bool):
        """Run DTODRL's node-then-location loop over the ready set.

        Returns per-task quantities in ``obs.ready_tids`` order so the trainer's
        PPO ratio stays well defined::

            logp[r] = log pi_node(task_r) + log pi_loc(location_r)

        which sums to the joint log-probability of the sequential decode.

        Both heads are sampled, as in the paper ("we will sample actions from
        distributions in order to collect more interaction experiences").  The
        host environment needs a {tid: location} dict and cannot carry a node
        order, so the sampled order is pinned on the observation object as
        ``_dtodrl_order``; the rollout buffer stores that same object by
        reference, letting ``evaluate()`` replay the exact ordering.  Without
        this, the Node Head would receive no policy gradient at all.
        """
        h, s = self._encode(obs)
        n_logits = self._node_logits(obs, h, s)
        value = self._value(h, s)

        # tid -> node index in the *graph*, used to index n_logits [N]; this is
        # obs.ready_idx[r], NOT the row r within the ready list.  Using r here
        # was a real bug: it indexed graph nodes 0..R-1 and left the Node Head
        # with a degenerate (effectively single-choice) distribution.
        tid_to_node = {int(t): int(obs.ready_idx[r])
                       for r, t in enumerate(obs.ready_tids)}
        pinned = getattr(obs, "_dtodrl_order", None) if teacher is not None else None
        if pinned is not None:
            # Replay the ordering that step() sampled for this epoch.
            remaining: List[int] = [int(t) for t in pinned
                                    if int(t) in tid_to_node]
            seen = set(remaining)
            remaining += [int(t) for t in obs.ready_tids if int(t) not in seen]
        else:
            remaining = [int(t) for t in obs.ready_tids]
        sampled_order: List[int] = []
        # Provisional admission ledger: mirrors DTODRL's EAT update, so the
        # node ordering genuinely competes for capacity.
        free = list(np.asarray(obs.free_slots, dtype=int)) \
            if obs.free_slots is not None else []
        cloud_free = int(obs.cloud_free_slots) if obs.cloud_free_slots is not None else 0

        actions: Dict[int, int] = {}
        logp_by_tid: Dict[int, torch.Tensor] = {}
        ent_by_tid: Dict[int, torch.Tensor] = {}

        while remaining:
            rem_rows = torch.as_tensor([tid_to_node[t] for t in remaining],
                                       device=self.device)
            sub = n_logits.index_select(0, rem_rows)
            node_dist = Categorical(logits=sub)
            if teacher is not None and pinned is not None:
                # Replay position: take the next pinned task.
                pick = remaining.index(int(pinned[len(sampled_order)]))
            elif greedy:
                pick = int(sub.argmax().item())
            else:
                pick = int(node_dist.sample().item())
            tid = remaining[pick]
            row = tid_to_node[tid]
            node_logp = node_dist.log_prob(torch.tensor(pick, device=self.device))
            node_ent = node_dist.entropy()

            hv = h.index_select(0, torch.tensor([row], device=self.device))
            loc_in = [hv, s.view(1, -1)]
            if getattr(self, "deadline_feat", False):
                ready_row = {int(t): r for r, t in enumerate(obs.ready_tids)}[tid]
                dl = torch.as_tensor(
                    obs.cand_deadline[ready_row], dtype=torch.float32,
                    device=self.device).view(1, -1)             # [1, 2]
                loc_in.append(dl)
            loc_logits = self.loc_head(torch.cat(loc_in, dim=-1))   # [1, A]
            ready_row = {int(t): r for r, t in enumerate(obs.ready_tids)}[tid]
            mask = torch.as_tensor(obs.ready_mask[ready_row],
                                   device=self.device).clone()
            # Admission feasibility from the provisional ledger.
            if free:
                for m in range(len(free)):
                    if free[m] <= 0:
                        mask[m + 1] = False
            if cloud_free <= 0:
                mask[self.n_actions - 1] = False
            if not bool(mask.any()):
                mask[0] = True                       # local is always feasible
            loc_logits = loc_logits.masked_fill(~mask.unsqueeze(0), NEG_INF)
            loc_dist = Categorical(logits=loc_logits)

            if teacher is not None and tid in teacher:
                a = int(teacher[tid])
                if a < 0 or a >= self.n_actions:
                    a = 0
                a_t = torch.tensor(a, device=self.device)
            elif greedy:
                a_t = loc_logits.argmax(dim=-1).squeeze(0)
                a = int(a_t.item())
            else:
                a_t = loc_dist.sample().squeeze(0)
                a = int(a_t.item())

            logp_by_tid[tid] = node_logp + loc_dist.log_prob(
                a_t.reshape(1)).squeeze(0)
            ent_by_tid[tid] = node_ent + loc_dist.entropy().squeeze(0)
            actions[tid] = a
            sampled_order.append(tid)

            if 1 <= a <= len(free):
                free[a - 1] -= 1
            elif a == self.n_actions - 1:
                cloud_free -= 1
            remaining.remove(tid)

        if teacher is None:
            # Persist the sampled order so evaluate() can replay this epoch.
            obs._dtodrl_order = list(sampled_order)

        order = [int(t) for t in obs.ready_tids]
        a_tensor = torch.as_tensor([actions[t] for t in order],
                                   dtype=torch.long, device=self.device)
        logp = torch.stack([logp_by_tid[t] for t in order]) if order else \
            torch.zeros(0, device=self.device)
        ent = torch.stack([ent_by_tid[t] for t in order]) if order else \
            torch.zeros(0, device=self.device)
        return actions, a_tensor, logp, ent, value, order

    # --- policy interface used by the trainer -------------------------
    @torch.no_grad()
    def step(self, obs: GraphObs):
        actions, a_t, logp, ent, value, _ = self._decode_epoch(obs, None, greedy=False)
        return actions, a_t, logp.detach(), float(value.item())

    @torch.no_grad()
    def act_greedy(self, obs: GraphObs) -> Dict[int, int]:
        actions, *_ = self._decode_epoch(obs, None, greedy=True)
        return actions

    def evaluate(self, obs: GraphObs, actions: torch.Tensor):
        # Replay the epoch with the taken locations to get their log-probs.
        teacher = {int(tid): int(actions[r].item())
                   for r, tid in enumerate(obs.ready_tids)}
        _a, _at, logp, ent, value, _ = self._decode_epoch(obs, teacher, greedy=False)
        return logp, ent, value


def eft_reduction_reward(env, prev_estimate: float | None) -> tuple[float, float]:
    """Paper Eq.22: reward = decrease of estimated mean AFT.

    The paper estimates the mean AFT of the *current partial plan* by assuming
    every not-yet-scheduled node runs locally, then rewards the step-wise
    reduction of that estimate.  We reconstruct the same quantity from the
    environment: nodes that still carry no location are treated as local, and
    the estimate is the mean per-application finish time of that hypothetical
    plan.

    Returns ``(reward, current_estimate)``; ``prev_estimate is None`` on the
    first step of an episode, where the paper's reward is 0 by definition.
    """
    app_finish = {}
    for app in env.apps:
        worst = 0.0
        for node in app.nodes.values():
            if node.finish_time >= 0:
                t_end = node.finish_time
            else:
                # Unscheduled remainder treated as local from now on.
                t_end = env.t + node.cycles / max(float(env.cfg["device"]["f_local"]), 1e-9)
            worst = max(worst, t_end)
        app_finish[app.app_id] = worst - app.arrival_time
    est = sum(app_finish.values()) / max(len(app_finish), 1)
    if prev_estimate is None:
        return 0.0, float(est)
    return float(prev_estimate - est), float(est)


def build_dtodrl_policy(env, cfg: dict) -> DTODRLPolicy:
    """Construct a DTODRL policy sized for ``env`` using the paper's Table II."""
    policy = DTODRLPolicy()
    import os
    dl = os.environ.get("DTODRL_DEADLINE_FEAT", "0") == "1"
    policy.build(node_dim=F_NODE, srv_dim=F_SRV, n_actions=env.n_actions,
                 deadline_feat=dl)
    return policy
