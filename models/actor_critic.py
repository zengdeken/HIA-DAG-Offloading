"""Graph actor-critic with pointer-style variable-length action head
(doc section 9.3) + centralized critic (doc 12.1). This is the proposed
backbone; at Phase 2 it is trained as `GAT-PPO` (no IA, no PSC yet).

Pointer head (supports a variable number of edge servers M):
    o_i        = [ h_i || z_i || c_n ]
    l_i(local) = MLP_loc(o_i)
    l_i(m)     = <W_q o_i, W_k e_m> / sqrt(d)        for m in 1..M
    l_i(cloud) = MLP_cld([ o_i || e_cloud ])
    pi(.|o_i)  = softmax( [l_i(local), l_i(1..M), l_i(cloud)] + log mask )
"""
import math

import torch
import torch.nn as nn

from .edge_aware_gat import EdgeAwareGAT
from .layer_pooling import LayerPooling
from .server_encoder import ServerEncoder
from .torch_utils import NEG_INF, mlp
from envs.featurizer import F_CAND


class GraphActorCritic(nn.Module):
    def __init__(self, node_dim, edge_dim, srv_dim, glb_dim,
                 hidden=64, heads=4, gat_layers=2):
        super().__init__()
        self.hidden = hidden
        self.srv = ServerEncoder(srv_dim, hidden)
        self.gat = EdgeAwareGAT(node_dim, edge_dim, ctx_dim=hidden,
                                hidden=hidden, heads=heads, n_layers=gat_layers)
        self.pool = LayerPooling(hidden)
        o_dim = 3 * hidden                       # [h_i || z_i || c_n]
        self.wq = nn.Linear(o_dim, hidden)
        self.wk = nn.Linear(hidden, hidden)
        self.loc_head = mlp([o_dim, hidden, 1])
        self.cld_head = mlp([o_dim + hidden, hidden, 1])
        # Action-conditional latency/energy/queue features.  The residual is
        # shared across local/edge/cloud and preserves variable M.
        self.candidate_head = mlp([F_CAND, hidden, 1])
        self.critic = mlp([3 * hidden + glb_dim, hidden, 1])

    def encode(self, t):
        """Shared trunk. `t` is a dict of tensors (see policies.to_tensor)."""
        e_edges, cloud_emb, c_n = self.srv(t["server_feat"], t["cloud_feat"])
        h = self.gat(t["node_feat"], t["edge_index"], t["edge_feat"], c_n)
        z = self.pool(h, t["group_id"], int(t["group_id"].max().item()) + 1
                      if t["group_id"].numel() else 1)
        return h, z, e_edges, cloud_emb, c_n

    def value(self, h, c_n, cloud_emb, glb):
        readout = torch.cat([h.mean(0), c_n, cloud_emb, glb], dim=-1)
        return self.critic(readout).squeeze(-1)               # scalar

    def policy_logits(self, h, z, e_edges, cloud_emb, c_n, ready_idx, mask, candidate_feat):
        R = ready_idx.size(0)
        hr = h.index_select(0, ready_idx)                     # [R, hidden]
        zr = z.index_select(0, ready_idx)
        cn = c_n.unsqueeze(0).expand(R, self.hidden)
        o = torch.cat([hr, zr, cn], dim=-1)                   # [R, 3h]
        q = self.wq(o)                                        # [R, hidden]
        k = self.wk(e_edges)                                  # [M, hidden]
        edge_logits = q @ k.t() / math.sqrt(self.hidden)      # [R, M]
        loc_logit = self.loc_head(o)                          # [R, 1]
        cld_in = torch.cat([o, cloud_emb.unsqueeze(0).expand(R, self.hidden)],
                           dim=-1)
        cld_logit = self.cld_head(cld_in)                     # [R, 1]
        logits = torch.cat([loc_logit, edge_logits, cld_logit], dim=-1)
        logits = logits + self.candidate_head(candidate_feat).squeeze(-1)
        return logits.masked_fill(~mask, NEG_INF)             # [R, M+2]

    def forward(self, t):
        h, z, e_edges, cloud_emb, c_n = self.encode(t)
        logits = self.policy_logits(h, z, e_edges, cloud_emb, c_n,
                                    t["ready_idx"], t["ready_mask"],
                                    t["candidate_feat"])
        value = self.value(h, c_n, cloud_emb, t["global_feat"])
        return logits, value
