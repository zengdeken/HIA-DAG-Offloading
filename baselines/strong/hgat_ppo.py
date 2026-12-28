"""HGAT-PPO strong baseline (IEEE IoT-J 2025, dependency-aware offloading).

Clean-room re-implementation of the published algorithm core, **not** an
official reproduction (the paper publishes no code):

* a heterogeneous graph whose nodes are the *servers* of the system
  (``local`` + ``M`` edge servers + ``cloud``), and whose edge weights are the
  observed *competition intensity* between those servers;
* a 2-layer, 4-head graph-attention encoder with edge-conditioned attention
  ``att(W_c h_i || W_c h_j || W_e e_ij)``;
* an actor that scores every ``(ready task, server)`` pair with a small
  interaction head over ``[task_emb || server_emb]`` plus a candidate-feature
  correction, emitting ``M + 2`` logits per ready sub-task (0 = local,
  ``1..M`` = edge, ``M + 1`` = cloud); the critic sits on the pooled graph
  state;
* PPO with the host project's clipped surrogate, SMDP-GAE and rollout buffer;
* sequential per-sub-task decoding inside one decision epoch (the same
  adaptation pattern as ``baselines/strong/dtodrl.py``), because
  ``MecDagEnv.step`` asserts that the joint action covers the ready set
  exactly.

Why two GAT layers
------------------
The paper reports that a third layer over-fits on the task graphs used in the
benchmark, so the faithful depth is 2.  The encoder concatenates the four
attention heads (no residual stream, no per-layer width growth) and finishes
with a LayerNorm, which keeps activations bounded without a residual path.

Action-space note (fact, not a limitation to be engineered around)
------------------------------------------------------------------
The actor head is a ``[n_ready, M+2]`` score matrix, so **its output dimension
is tied to the number of edge servers M**.  Changing ``env.n_edges`` changes
``n_actions`` and therefore requires re-initialising and re-training the
policy; a checkpoint trained with one M cannot be loaded into a policy sized
for another M.  This is an inherent property of the action space, not an
implementation shortcut.

Server-node feature block
-------------------------
``GraphObs`` exposes normalised features for the ``M`` edge servers
(``server_feat``, ``F_SRV``) and for the cloud (``cloud_feat``, ``F_SRV``) but
not for the local execution device.  The policy therefore builds the local
node's base block as zeros and adds, **inside this module only**, four
handcrafted features per server:

1. number of currently ready sub-tasks that would pick this server
   (normalised by the ready-set size),
2. available admission capacity relative to the roomiest server,
3. estimated load (mean action-conditional total latency of the tasks that
   prefer this server, normalised by the candidate-feature clip),
4. feasibility (admission capacity > 0; local is always feasible).

A 3-way server-type one-hot (local / edge / cloud) removes the ambiguity of
the zero local block.  ``envs/featurizer.py`` is not modified.

Actor score centring (why the logits are re-centred)
---------------------------------------------------
A raw score matrix is dominated by a *task-independent per-action bias* right
after random init: the cloud node's embedding differs systematically from the
edge nodes, so an untrained - and, with 3 PPO steps, an already-updated -
policy arg-maxes the same action for every ready sub-task and degenerates
(measured: 5/5 ready tasks -> cloud, episode cost 11.99 vs. 3.37 for the
centred head).  ``_forward`` therefore subtracts, for every action, the mean
score over the current ready set, leaving only *task-relative* preferences
across servers.  The transform is applied to logits only, so the actor is
still a valid categorical policy over ``M + 2`` actions, but it cannot waste
capacity (and training steps) on a constant action shift.

Edge weight (competition intensity)
-----------------------------------
For every ready sub-task the policy takes its cheapest feasible action from
``GraphObs.candidate_feat[:, :, 3]`` (the action-conditional ``total_time``
estimate already produced by ``env.estimate_action``) as its *preferred*
server.  With ``W[r, s] = 1[preferred(r) == s]`` and ``F[r, s] = 1[a = s is
physically feasible for r]``, the directed count ``C = W^T F`` counts the ready
tasks that compete for server ``i`` while still being able to overflow to
``j``.  The scalar edge attribute is the symmetric normalised count
``e_ij = (C_ij + C_ji) / (2 * n_ready)``, which is exactly "how many ready
tasks are simultaneously pressing on both servers".

PPO settings (paper-consistent)
-------------------------------
``clip = 0.2``, ``lr = 2e-4``, ``gamma = 0.99``, ``GAE lambda = 0.95``,
``3`` update epochs, rollouts collected at episode granularity.  The reward is
the host environment's ``shaped``/``budgeted`` reward taken verbatim; no
auxiliary objective is added.

Pure PyTorch: ``torch_geometric`` / ``dgl`` are deliberately not required.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from torch.distributions import Categorical

from envs.featurizer import F_CAND, F_GLB, F_NODE, F_SRV, Featurizer, GraphObs

NEG_INF = -1.0e9


@dataclass(frozen=True)
class HGATArchitecture:
    """Encoder / head sizes.

    ``gat_layers=2`` follows the paper's over-fitting observation; four heads
    are the paper's multi-head choice.
    """
    gat_layers: int = 2
    gat_hidden: int = 32
    gat_heads: int = 4
    task_hidden: int = 64
    critic_hidden: int = 64
    cand_hidden: int = 16
    dropout: float = 0.0


# ----------------------------------------------------------------------
# Edge-conditioned graph attention (pure torch, dense single graph)
# ----------------------------------------------------------------------
class EdgeGATLayer(nn.Module):
    """One GAT layer with scalar edge attributes on a dense adjacency.

    Attention score for head ``h`` and pair ``(i, j)``::

        e_ij^h = LeakyReLU(a_src^h . W h_i + a_dst^h . W h_j + w_e^h * e_ij)

    which is the paper's ``att(W_c h_i || W_c h_j || W_e e_ij)`` with the edge
    projection collapsed to a per-head scalar.  The graph is complete (all
    server pairs exist, possibly with zero competition), so the dense
    ``[N, N, 1]`` edge tensor is both simple and exact.
    """

    def __init__(self, in_dim: int, out_dim: int, heads: int,
                 edge_dim: int, dropout: float = 0.0):
        super().__init__()
        self.heads = heads
        self.out_dim = out_dim
        self.w = nn.Linear(in_dim, heads * out_dim, bias=False)
        self.w_e = nn.Linear(edge_dim, heads, bias=False)
        self.a_src = nn.Parameter(torch.zeros(heads, out_dim))
        self.a_dst = nn.Parameter(torch.zeros(heads, out_dim))
        nn.init.xavier_uniform_(self.w.weight)
        nn.init.xavier_uniform_(self.a_src.unsqueeze(0))
        nn.init.xavier_uniform_(self.a_dst.unsqueeze(0))
        self.leaky = nn.LeakyReLU(0.2)
        self.dropout = dropout

    def forward(self, h: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        """h: [N, in_dim]; edge_attr: [N, N, edge_dim]."""
        N = h.size(0)
        if N == 0:
            return h.new_zeros((0, self.heads * self.out_dim))
        wf = self.w(h).view(N, self.heads, self.out_dim)             # [N,H,D]
        e_src = (wf * self.a_src).sum(-1)                            # [N,H]
        e_dst = (wf * self.a_dst).sum(-1)                            # [N,H]
        # [N,N,H] = pairwise node term + edge term
        scores = self.leaky(
            e_src.unsqueeze(1) + e_dst.unsqueeze(0)
            + self.w_e(edge_attr)
        )
        attn = torch.softmax(scores, dim=1)                          # over j
        if self.training and self.dropout > 0:
            attn = Fn.dropout(attn, self.dropout)
        out = torch.einsum("ijh,jhd->ihd", attn, wf)                 # [N,H,D]
        return out.reshape(N, self.heads * self.out_dim)


class HGATEncoder(nn.Module):
    """Stack of edge-conditioned GAT layers followed by LayerNorm."""

    def __init__(self, in_dim: int, arch: HGATArchitecture, edge_dim: int = 1):
        super().__init__()
        per_layer_out = arch.gat_hidden * arch.gat_heads
        dims = [in_dim] + [per_layer_out] * (arch.gat_layers - 1)
        self.layers = nn.ModuleList([
            EdgeGATLayer(dims[i], arch.gat_hidden, arch.gat_heads, edge_dim,
                         arch.dropout)
            for i in range(arch.gat_layers)
        ])
        self.out_dim = per_layer_out
        self.norm = nn.LayerNorm(self.out_dim)

    def forward(self, x: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.layers:
            h = Fn.elu(layer(h, edge_attr))
        return self.norm(h)


# ----------------------------------------------------------------------
# HGAT-PPO policy
# ----------------------------------------------------------------------
class HGATPPOPolicy(nn.Module):
    """Server-graph GAT encoder + per-task actor + graph critic, trained by PPO.

    The policy consumes ``GraphObs`` and exposes the same interface as the
    other learned baselines::

        policy.step(obs)      -> (actions, action_tensor, logp, value)
        policy.evaluate(obs, a) -> (logp, entropy, value)        # PPO update
        policy.act_greedy(obs) -> {tid: action}
        policy.act(env)        -> {tid: action}                  # RulePolicy API
    """

    name = "hgat_ppo"

    def __init__(self, arch: Optional[HGATArchitecture] = None):
        super().__init__()
        self.arch = arch or HGATArchitecture()
        self.device = "cpu"
        self.n_actions: Optional[int] = None
        self.encoder: Optional[HGATEncoder] = None
        self.task_mlp: Optional[nn.Module] = None
        self.actor_pair: Optional[nn.Module] = None
        self.cand_head: Optional[nn.Module] = None
        self.critic: Optional[nn.Module] = None
        self.featurizer: Optional[Featurizer] = None

    # --- construction ------------------------------------------------
    def build(self, n_actions: int) -> "HGATPPOPolicy":
        """Size the network; ``n_actions == M + 2`` doubles as the node count."""
        if self.n_actions is not None:
            return self
        self.n_actions = int(n_actions)
        a = self.arch
        # F_SRV base block + 4 handcrafted server features + 3-way type one-hot.
        node_in = F_SRV + 4 + 3
        self.encoder = HGATEncoder(node_in, a, edge_dim=1)
        out = self.encoder.out_dim

        self.task_mlp = nn.Sequential(
            nn.Linear(F_NODE + F_GLB, a.task_hidden), nn.Tanh(),
            nn.Linear(a.task_hidden, out), nn.Tanh(),
        )
        # (task, server) interaction head over the concatenated embeddings.  The
        # final logits are re-centred per action across the ready set (see
        # ``_forward``) so the actor can only express *task-dependent*
        # preferences: a task-independent per-action bias is not just
        # uninformative here, it is destructive (an untrained or freshly
        # updated policy arg-maxes the same server for every ready sub-task and
        # collapses to cloud-only, episode cost 12.0).  Centring removes exactly
        # that component and leaves the relative comparison across servers.
        self.actor_pair = nn.Sequential(
            nn.Linear(2 * out, out), nn.Tanh(), nn.Linear(out, 1),
        )
        # Candidate-feature correction (per (task, action) estimate features).
        self.cand_head = nn.Sequential(
            nn.Linear(F_CAND, a.cand_hidden), nn.Tanh(),
            nn.Linear(a.cand_hidden, 1),
        )
        nn.init.zeros_(self.cand_head[-1].weight)
        nn.init.zeros_(self.cand_head[-1].bias)
        self.critic = nn.Sequential(
            nn.Linear(2 * out + F_GLB, a.critic_hidden), nn.Tanh(),
            nn.Linear(a.critic_hidden, 1),
        )
        return self

    def to_device(self, device):
        self.device = device
        return self.to(device)

    # --- observation -> tensors --------------------------------------
    def _server_graph(self, obs: GraphObs) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build node features [S, 5+4+3] and edge weights [S, S, 1].

        ``S == M + 2 == n_actions`` by construction: node index and action
        index denote the same server (0 local, 1..M edge, M+1 cloud).
        """
        M = int(obs.server_feat.shape[0])
        S = M + 2
        if S != self.n_actions:
            raise ValueError(
                f"server/action mismatch: graph has {S} server nodes but the "
                f"policy was built for n_actions={self.n_actions}; changing "
                "n_edges requires re-initialising and re-training the policy."
            )
        base = np.zeros((S, F_SRV), dtype=np.float32)
        if M:
            base[1:M + 1] = obs.server_feat
        base[M + 1] = np.asarray(obs.cloud_feat, dtype=np.float32)

        extra, comp = self._competition_features(obs, S, M)

        kind = np.zeros((S, 3), dtype=np.float32)
        kind[0, 0] = 1.0                       # local
        if M:
            kind[1:M + 1, 1] = 1.0             # edge servers
        kind[M + 1, 2] = 1.0                   # cloud

        x_np = np.concatenate([base, extra, kind], axis=-1).astype(np.float32)
        edge_np = comp[:, :, None].astype(np.float32)
        return (torch.as_tensor(x_np, device=self.device),
                torch.as_tensor(edge_np, device=self.device))

    def _competition_features(self, obs: GraphObs, S: int, M: int):
        """4 handcrafted per-server features + the competition adjacency."""
        R = len(obs.ready_tids)
        free = (np.asarray(obs.free_slots, dtype=np.float32)
                if obs.free_slots is not None else np.zeros(0, np.float32))
        cloud_free = (float(obs.cloud_free_slots)
                      if obs.cloud_free_slots is not None else 0.0)

        free_vec = np.zeros(S, dtype=np.float32)
        free_vec[0] = 1.0                      # local admission is unbounded
        if M:
            free_vec[1:M + 1] = free[:M]
        free_vec[M + 1] = cloud_free

        cap_ratio = np.clip(free_vec / max(1.0, float(free_vec.max())), 0.0, 1.0)
        feasible = (free_vec > 0).astype(np.float32)
        feasible[0] = 1.0                      # local is always feasible

        cand = (np.asarray(obs.candidate_feat, dtype=np.float32)
                if obs.candidate_feat is not None else None)
        mask = np.asarray(obs.ready_mask, dtype=bool)
        want = np.zeros((R, S), dtype=np.float32)
        count = np.zeros(S, dtype=np.float32)
        load = np.zeros(S, dtype=np.float32)

        if R and cand is not None:
            # Preferred server = cheapest feasible total_time estimate.
            tt = cand[:, :, 3].astype(np.float64).copy()
            tt[~mask] = np.inf
            pref = np.argmin(tt, axis=1)
            want[np.arange(R), pref] = 1.0
            count = want.sum(axis=0)
            for s in range(S):
                rows = pref == s
                if not rows.any():
                    continue
                vals = tt[rows, s]
                vals = vals[np.isfinite(vals)]
                if vals.size:
                    # candidate feature 3 is clipped to [0, 8] by the featurizer
                    load[s] = float(np.clip(vals.mean() / 8.0, 0.0, 1.0))

        # Directed competition counts -> symmetric normalised intensity.
        comp = np.zeros((S, S), dtype=np.float64)
        if R:
            feas = mask.astype(np.float64)
            directed = want.T @ feas                     # [S, S]
            comp = 0.5 * (directed + directed.T) / float(R)
        comp = np.clip(comp, 0.0, 1.0).astype(np.float32)

        extra = np.stack([
            count / max(R, 1),
            cap_ratio,
            load,
            feasible,
        ], axis=-1).astype(np.float32)
        return extra, comp

    def _forward(self, obs: GraphObs):
        """Encode servers/tasks and score every (ready task, action) pair."""
        if self.encoder is None:
            raise RuntimeError("call build(env.n_actions) before the policy is used")
        S = int(self.n_actions)
        x, edge = self._server_graph(obs)
        srv = self.encoder(x, edge)                                  # [S, D]
        out_dim = srv.size(-1)

        R = len(obs.ready_tids)
        if R:
            rows = np.asarray(obs.ready_idx, dtype=np.int64)
            g = np.asarray(obs.global_feat, dtype=np.float32)
            task_in = np.concatenate(
                [obs.node_feat[rows], np.repeat(g[None, :], R, axis=0)], axis=-1
            ).astype(np.float32)
            task_emb = self.task_mlp(
                torch.as_tensor(task_in, device=self.device))        # [R, D]
            cand = torch.as_tensor(
                np.asarray(obs.candidate_feat, dtype=np.float32),
                device=self.device)                                  # [R, A, F]
            pair = torch.cat(
                [task_emb.unsqueeze(1).expand(-1, S, -1),
                 srv.unsqueeze(0).expand(R, -1, -1)], dim=-1)      # [R, S, 2D]
            logits = (self.actor_pair(pair).squeeze(-1)
                      + self.cand_head(cand).squeeze(-1))            # [R, A]
            if R > 1:
                logits = logits - logits.mean(dim=0, keepdim=True)
            pooled_task = task_emb.mean(dim=0)
        else:
            task_emb = torch.zeros((0, out_dim), device=self.device)
            logits = torch.zeros((0, S), device=self.device)
            pooled_task = torch.zeros(out_dim, device=self.device)

        g_t = torch.as_tensor(
            np.asarray(obs.global_feat, dtype=np.float32), device=self.device)
        value = self.critic(torch.cat(
            [srv.mean(dim=0), pooled_task, g_t], dim=-1)).squeeze(-1)
        return srv, task_emb, logits, value

    # --- sequential decode within one decision epoch ------------------
    def _decode_epoch(self, obs: GraphObs,
                      teacher: Optional[Dict[int, int]] = None,
                      greedy: bool = False):
        """Assign one action per ready sub-task, in sequence.

        The joint action is the product of per-position categorical choices
        over ``(remaining task, action)``; the sum of the returned log-probs is
        therefore the joint log-probability of the whole epoch.  A provisional
        admission ledger mirrors ``env``'s capacity limits so that a sampled
        joint action rarely needs the environment's overflow projection.
        """
        srv, task_emb, logits, value = self._forward(obs)
        A = int(self.n_actions)
        R = len(obs.ready_tids)
        if R == 0:
            empty_l = torch.empty(0, dtype=torch.long, device=self.device)
            empty_f = torch.empty(0, dtype=torch.float32, device=self.device)
            return {}, empty_l, empty_f, empty_f, value, []

        tid_to_row = {int(t): r for r, t in enumerate(obs.ready_tids)}
        mask_np = np.asarray(obs.ready_mask, dtype=bool).copy()

        free = ([int(x) for x in np.asarray(obs.free_slots).tolist()]
                if obs.free_slots is not None else [])
        cloud_free = (int(obs.cloud_free_slots)
                      if obs.cloud_free_slots is not None else 0)

        pinned = getattr(obs, "_hgat_order", None) if teacher is not None else None
        if pinned:
            order = [int(t) for t in pinned if int(t) in tid_to_row]
            seen = set(order)
            order += [int(t) for t in obs.ready_tids if int(t) not in seen]
        else:
            order = [int(t) for t in obs.ready_tids]

        remaining = list(order)
        actions: Dict[int, int] = {}
        logp_by_tid: Dict[int, torch.Tensor] = {}
        ent_by_tid: Dict[int, torch.Tensor] = {}
        chosen_order: List[int] = []

        for _ in range(R):
            rows = torch.as_tensor([tid_to_row[t] for t in remaining],
                                   dtype=torch.long, device=self.device)
            sub = logits.index_select(0, rows)                       # [n, A]

            # Feasibility: epoch mask + provisional ledger; local always legal.
            sub_mask = mask_np[[tid_to_row[t] for t in remaining]].copy()
            for m in range(len(free)):
                if free[m] <= 0:
                    sub_mask[:, m + 1] = False
            if cloud_free <= 0:
                sub_mask[:, A - 1] = False
            sub_mask[:, 0] = True
            sub = sub.masked_fill(
                ~torch.as_tensor(sub_mask, device=self.device), NEG_INF)
            flat = sub.reshape(-1)
            dist = Categorical(logits=flat)

            if teacher is not None:
                tid = int(order[len(chosen_order)])
                a = int(teacher.get(tid, 0))
                if a < 0 or a >= A or not bool(sub_mask[remaining.index(tid), a]):
                    a = 0
                idx = remaining.index(tid) * A + a
                pick = torch.tensor(idx, device=self.device)
            elif greedy:
                idx = int(flat.argmax().item())
                pick = torch.tensor(idx, device=self.device)
                tid = remaining[idx // A]
                a = idx % A
            else:
                pick = dist.sample()
                idx = int(pick.item())
                tid = remaining[idx // A]
                a = idx % A

            logp_by_tid[tid] = dist.log_prob(pick.reshape(()))
            ent_by_tid[tid] = dist.entropy()
            actions[tid] = a
            chosen_order.append(tid)

            if 1 <= a <= len(free):
                free[a - 1] -= 1
            elif a == A - 1:
                cloud_free -= 1
            remaining.remove(tid)

        if teacher is None:
            # Persist the sampled ordering so `evaluate` can replay this epoch.
            obs._hgat_order = list(chosen_order)

        out_order = [int(t) for t in obs.ready_tids]
        a_tensor = torch.as_tensor([actions[t] for t in out_order],
                                   dtype=torch.long, device=self.device)
        logp = torch.stack([logp_by_tid[t] for t in out_order])
        ent = torch.stack([ent_by_tid[t] for t in out_order])
        return actions, a_tensor, logp, ent, value, out_order

    # --- interfaces ---------------------------------------------------
    @torch.no_grad()
    def step(self, obs: GraphObs):
        actions, a_t, logp, _ent, value, _ = self._decode_epoch(obs, None, False)
        return actions, a_t, logp.detach(), float(value.item())

    @torch.no_grad()
    def act_greedy(self, obs: GraphObs) -> Dict[int, int]:
        actions, *_ = self._decode_epoch(obs, None, True)
        return actions

    def evaluate(self, obs: GraphObs, actions: torch.Tensor):
        teacher = {int(t): int(actions[r].item())
                   for r, t in enumerate(obs.ready_tids)}
        _a, _at, logp, ent, value, _ = self._decode_epoch(obs, teacher, False)
        return logp, ent, value

    def act(self, env) -> Dict[int, int]:
        """RulePolicy-compatible entry point used by ``baselines.base``."""
        if self.featurizer is None:
            self.featurizer = Featurizer(env.cfg)
        return self.act_greedy(self.featurizer(env))


def build_hgat_policy(env, cfg: dict) -> HGATPPOPolicy:
    """Construct an HGAT-PPO policy sized for ``env`` from config metadata."""
    meta = cfg.get("strong_baseline", {}).get("hgat_ppo", {})
    arch = HGATArchitecture(
        gat_layers=int(meta.get("gat_layers", 2)),
        gat_hidden=int(meta.get("gat_hidden", 32)),
        gat_heads=int(meta.get("gat_heads", 4)),
        task_hidden=int(meta.get("task_hidden", 64)),
        critic_hidden=int(meta.get("critic_hidden", 64)),
        cand_hidden=int(meta.get("cand_hidden", 16)),
        dropout=float(meta.get("dropout", 0.0)),
    )
    return HGATPPOPolicy(arch).build(env.n_actions)
