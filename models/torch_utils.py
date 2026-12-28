"""Torch helpers: scatter ops (no torch_geometric dependency) + small MLP.

We deliberately avoid torch_geometric so the project installs with a plain
`pip install torch` on any cloud server (no CUDA-version-matched PyG wheels).
All graph ops are implemented with native scatter_add / scatter_reduce.
"""
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

NEG_INF = -1e9


def scatter_add(src: torch.Tensor, index: torch.Tensor,
                dim_size: int) -> torch.Tensor:
    """Sum rows of src [E, D] into out [dim_size, D] grouped by index [E]."""
    out = torch.zeros((dim_size, src.size(-1)), device=src.device,
                      dtype=src.dtype)
    idx = index.unsqueeze(-1).expand_as(src)
    return out.scatter_add(0, idx, src)


def scatter_softmax(logits: torch.Tensor, index: torch.Tensor,
                    dim_size: int) -> torch.Tensor:
    """Softmax over rows sharing the same index. logits [E, H] -> alpha [E, H].
    Numerically stable via per-group max subtraction."""
    if logits.numel() == 0:
        return logits
    H = logits.size(-1)
    idx = index.unsqueeze(-1).expand_as(logits)
    max_per = torch.full((dim_size, H), NEG_INF, device=logits.device,
                         dtype=logits.dtype)
    max_per = max_per.scatter_reduce(0, idx, logits, reduce="amax",
                                     include_self=False)
    max_gather = max_per.gather(0, idx)
    exp = torch.exp(logits - max_gather)
    sum_per = torch.zeros((dim_size, H), device=logits.device,
                          dtype=logits.dtype).scatter_add(0, idx, exp)
    sum_gather = sum_per.gather(0, idx)
    return exp / (sum_gather + 1e-16)


def mlp(sizes: List[int], act=nn.ReLU, out_act=None) -> nn.Sequential:
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(act())
    if out_act is not None:
        layers.append(out_act())
    return nn.Sequential(*layers)
