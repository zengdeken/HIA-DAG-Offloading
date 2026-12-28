"""Edge-attribute-aware Graph Attention encoder (doc section 9.1).

Single-head form (doc eq.):
    alpha_ij = softmax_{j in N(i)} MLP[ W h_i || W h_j || U e_ij || c_n ]
    h_i'     = ELU( sum_j alpha_ij W h_j  +  W_self h_i )

Implemented as multi-head edge-list message passing with manual scatter
softmax (models.torch_utils). A self transform W_self guarantees a
representation for nodes with no incoming edges (sources / single-node apps).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .torch_utils import scatter_add, scatter_softmax


class EdgeAwareGATLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, edge_dim: int,
                 ctx_dim: int, heads: int = 4):
        super().__init__()
        assert out_dim % heads == 0, "out_dim must be divisible by heads"
        self.heads, self.d = heads, out_dim // heads
        self.lin = nn.Linear(in_dim, out_dim)
        self.lin_self = nn.Linear(in_dim, out_dim)
        self.lin_edge = nn.Linear(edge_dim, out_dim)
        self.lin_ctx = nn.Linear(ctx_dim, out_dim)
        self.att = nn.Linear(4 * self.d, 1)
        self.leaky = nn.LeakyReLU(0.2)

    def forward(self, x, edge_index, edge_feat, ctx):
        N, H, d = x.size(0), self.heads, self.d
        Wh = self.lin(x).view(N, H, d)
        self_msg = self.lin_self(x).view(N, H, d)
        if edge_index.size(1) == 0:
            return F.elu(self_msg).reshape(N, H * d)
        dst, src = edge_index[0], edge_index[1]
        We = self.lin_edge(edge_feat).view(-1, H, d)
        Wc = self.lin_ctx(ctx).view(1, H, d)
        m_src = Wh.index_select(0, src)
        m_dst = Wh.index_select(0, dst)
        Wc_e = Wc.expand(We.size(0), H, d)
        score_in = torch.cat([m_dst, m_src, We, Wc_e], dim=-1)
        logits = self.att(self.leaky(score_in)).squeeze(-1)        # [E, H]
        alpha = scatter_softmax(logits, dst, N)                    # [E, H]
        msg = (alpha.unsqueeze(-1) * m_src).reshape(-1, H * d)     # [E, H*d]
        agg = scatter_add(msg, dst, N).view(N, H, d)
        return F.elu(agg + self_msg).reshape(N, H * d)


class EdgeAwareGAT(nn.Module):
    def __init__(self, node_dim: int, edge_dim: int, ctx_dim: int,
                 hidden: int = 64, heads: int = 4, n_layers: int = 2):
        super().__init__()
        self.input = nn.Linear(node_dim, hidden)
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(n_layers)])
        self.layers = nn.ModuleList([
            EdgeAwareGATLayer(hidden, hidden, edge_dim, ctx_dim, heads)
            for _ in range(n_layers)])

    def forward(self, node_feat, edge_index, edge_feat, ctx):
        h = F.elu(self.input(node_feat))
        for norm, layer in zip(self.norms, self.layers):
            h = h + layer(norm(h), edge_index, edge_feat, ctx)   # residual
        return h
