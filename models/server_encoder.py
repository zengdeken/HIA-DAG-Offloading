"""Server encoder (doc section 9.1): e_m = MLP(s_m), c_n = AttnPool({e_m})."""
import torch
import torch.nn as nn

from .torch_utils import mlp


class ServerEncoder(nn.Module):
    def __init__(self, srv_dim: int, hidden: int = 64):
        super().__init__()
        self.enc = mlp([srv_dim, hidden, hidden])
        self.att = nn.Linear(hidden, 1)

    def forward(self, server_feat, cloud_feat):
        """server_feat [M, srv_dim], cloud_feat [srv_dim] ->
        (e_edges [M, hidden], cloud_emb [hidden], c_n [hidden])."""
        e_edges = self.enc(server_feat)                       # [M, hidden]
        cloud_emb = self.enc(cloud_feat.unsqueeze(0)).squeeze(0)
        w = torch.softmax(self.att(e_edges), dim=0)           # [M, 1]
        c_n = (w * e_edges).sum(0)                            # [hidden]
        return e_edges, cloud_emb, c_n
