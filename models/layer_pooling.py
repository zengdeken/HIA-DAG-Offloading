"""Attention layer pooling (doc 9.2): z_{k,l} = sum_i beta_i^pool h_i over the
nodes of layer l in app k. Returns a per-node tensor z_of_node so each ready
task can be given its own layer context. (Modeling design, not a contribution.)
"""
import torch
import torch.nn as nn

from .torch_utils import scatter_add, scatter_softmax


class LayerPooling(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.att = nn.Linear(hidden, 1)

    def forward(self, h, group_id, n_groups):
        logits = self.att(h)                                  # [N, 1]
        alpha = scatter_softmax(logits, group_id, n_groups)   # [N, 1]
        z_groups = scatter_add(alpha * h, group_id, n_groups)  # [G, hidden]
        return z_groups.index_select(0, group_id)             # [N, hidden]
