"""Structured GAT-RGD potential network.

The potential follows the requirements document more closely than the previous
single-scalar value regressor.  From the *initial* graph/state of an episode it
predicts:

* application reward prediction R_hat_k in (0, 1);
* confidence gate q_k in [0, 1];
* layer weights omega_{k,l} (softmax within each application);
* node weights beta_i (softmax within each layer).

The auxiliary head still predicts the bounded QoS utility
    R_hat_k ~= exp(-C_k),
which is converted to a cost estimate without adding another head:
    C_hat_k = -log(R_hat_k).
The frozen node contribution is
    u_i = (q_k C_hat_k / K) omega_{k,l(i)} beta_i
and the state potential is the negative remaining cost contribution
    Phi(s) = -sum_i u_i 1{i unfinished}.

Thus Phi(terminal)=0 by construction and completion events release positive
PBRS shaping mass.  ``trace_values`` computes all states of a trajectory using
one set of episode-frozen contributions while keeping gradients for RGD.
"""
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from envs.featurizer import F_NODE, F_EDGE, F_SRV
from .edge_aware_gat import EdgeAwareGAT
from .server_encoder import ServerEncoder
from .torch_utils import mlp

_FINISHED_COL = 9


def _pot_tensors(obs, device):
    return dict(
        node_feat=torch.as_tensor(obs.node_feat, device=device,
                                  dtype=torch.float32),
        edge_index=torch.as_tensor(obs.edge_index, device=device,
                                   dtype=torch.long),
        edge_feat=torch.as_tensor(obs.edge_feat, device=device,
                                  dtype=torch.float32),
        group_id=torch.as_tensor(obs.group_id, device=device,
                                 dtype=torch.long),
        app_id=torch.as_tensor(obs.app_id, device=device, dtype=torch.long),
        server_feat=torch.as_tensor(obs.server_feat, device=device,
                                    dtype=torch.float32),
        cloud_feat=torch.as_tensor(obs.cloud_feat, device=device,
                                   dtype=torch.float32),
    )


def _segment_mean(x: torch.Tensor, ids: torch.Tensor, n: int) -> torch.Tensor:
    if n <= 0:
        return x.new_zeros((0, x.size(-1)))
    out = x.new_zeros((n, x.size(-1)))
    cnt = x.new_zeros((n, 1))
    out.index_add_(0, ids, x)
    cnt.index_add_(0, ids, x.new_ones((x.size(0), 1)))
    return out / cnt.clamp_min(1.0)


def _segment_softmax(logits: torch.Tensor, ids: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.zeros_like(logits)
    for j in range(n):
        mask = ids == j
        if bool(mask.any()):
            out[mask] = torch.softmax(logits[mask], dim=0)
    return out


class GATPotential(nn.Module):
    name = "gat_rgd_structured"

    def __init__(self, node_dim=F_NODE, edge_dim=F_EDGE, srv_dim=F_SRV,
                 hidden=64, heads=4, gat_layers=2,
                 uniform_beta=False, backbone="gat",
                 state_dependent=False):  # armU
        super().__init__()
        self.hidden = hidden
        self.uniform_beta = bool(uniform_beta)
        self.state_dependent = bool(state_dependent)  # armU
        self.backbone = str(backbone)
        if self.backbone == "mlp":
            # Ablation (MLP-RGD): no DAG-edge / server-context structure,
            # node features are encoded by a flat MLP.
            self.node_mlp = mlp([node_dim, hidden, hidden])
        else:
            self.srv = ServerEncoder(srv_dim, hidden)
            self.gat = EdgeAwareGAT(node_dim, edge_dim, ctx_dim=hidden,
                                    hidden=hidden, heads=heads,
                                    n_layers=gat_layers)
        self.app_reward_head = mlp([2 * hidden, hidden, 1])
        self.app_gate_head = mlp([2 * hidden, hidden, 1])
        self.layer_score = mlp([2 * hidden, hidden, 1])
        self.node_score = mlp([hidden, hidden, 1])
        self.device = "cpu"

    def to_device(self, device):
        self.device = device
        return self.to(device)

    def contributions(self, initial_obs):
        """Return differentiable frozen node contributions and diagnostics."""
        t = _pot_tensors(initial_obs, self.device)
        if self.backbone == "mlp":
            h = torch.relu(self.node_mlp(t["node_feat"]))
            c_n = torch.zeros(self.hidden, device=self.device)
        else:
            _, _, c_n = self.srv(t["server_feat"], t["cloud_feat"])
            h = self.gat(t["node_feat"], t["edge_index"], t["edge_feat"], c_n)
        app_id, group_id = t["app_id"], t["group_id"]
        n_apps = int(app_id.max().item()) + 1 if app_id.numel() else 0
        n_groups = int(group_id.max().item()) + 1 if group_id.numel() else 0

        app_h = _segment_mean(h, app_id, n_apps)
        app_ctx = torch.cat([app_h,
                             c_n.unsqueeze(0).expand(n_apps, self.hidden)], dim=-1)
        # The environment defines R_k = exp(-C_k), hence R_k is in (0, 1].
        # Matching that range makes the auxiliary regression well conditioned.
        r_hat = torch.sigmoid(self.app_reward_head(app_ctx).squeeze(-1))
        q = torch.sigmoid(self.app_gate_head(app_ctx).squeeze(-1))

        group_h = _segment_mean(h, group_id, n_groups)
        # Every group belongs to exactly one application.
        group_app = torch.zeros(n_groups, device=self.device, dtype=torch.long)
        for g in range(n_groups):
            idx = torch.nonzero(group_id == g, as_tuple=False).squeeze(-1)
            if idx.numel():
                group_app[g] = app_id[idx[0]]
        layer_in = torch.cat([group_h, app_h.index_select(0, group_app)], dim=-1)
        layer_logits = self.layer_score(layer_in).squeeze(-1)
        omega = _segment_softmax(layer_logits, group_app, n_apps)

        node_logits = self.node_score(h).squeeze(-1)
        beta = _segment_softmax(node_logits, group_id, n_groups)
        if self.uniform_beta:
            # Ablation (Layer-only): beta_i fixed uniform within each layer,
            # so credit decomposition stops at layer granularity.
            sizes = torch.zeros(n_groups, device=self.device)
            sizes.index_add_(0, group_id,
                             torch.ones(group_id.numel(), device=self.device))
            beta = (1.0 / sizes.clamp_min(1.0)).index_select(0, group_id)
        # PPO is trained with sparse negative application cost:
        #   r_n = -(1/K) * sum_{apps finishing at n} C_k.
        # Keep the bounded utility predictor R_hat_k, but convert it to the
        # matching cost scale C_hat_k = -log(R_hat_k). This aligns Phi with the
        # actual training return without introducing another prediction head.
        c_hat = -torch.log(r_hat.clamp_min(1e-6))
        team_scale = 1.0 / max(n_apps, 1)
        u = (team_scale * q.index_select(0, app_id)
             * c_hat.index_select(0, app_id)
             * omega.index_select(0, group_id) * beta)
        return u, dict(r_hat=r_hat, c_hat=c_hat, q=q, omega=omega, beta=beta,
                       group_app=group_app)

    def trace_values(self, observations: Sequence, return_aux: bool = False):
        """Phi(s_0..s_{N-1}) using one episode-frozen u_i vector."""
        if not observations:
            empty = torch.zeros(0, device=self.device)
            return (empty, {}) if return_aux else empty
        u0, aux = self.contributions(observations[0])
        vals = []
        for obs in observations:
            finished = torch.as_tensor(obs.node_feat[:, _FINISHED_COL],
                                       device=self.device, dtype=torch.float32)
            if self.state_dependent:
                u, _ = self.contributions(obs)
            else:
                u = u0
            vals.append(-(u * (1.0 - finished)).sum())
        out = torch.stack(vals)
        return (out, aux) if return_aux else out

    def forward(self, obs) -> torch.Tensor:
        return self.trace_values([obs])[0]

    @torch.no_grad()
    def potential(self, obs) -> float:
        return float(self.forward(obs).item())

    @torch.no_grad()
    def trace_potentials(self, observations: Sequence):
        return [float(v) for v in self.trace_values(observations).cpu().tolist()]


def build_potential(cfg: dict) -> GATPotential:
    m = cfg.get("model", {})
    psc = cfg.get("psc", {})
    return GATPotential(hidden=m.get("hidden", 64), heads=m.get("heads", 4),
                        gat_layers=m.get("gat_layers", 2),
                        uniform_beta=bool(psc.get("potential_uniform_beta", False)),
                        state_dependent=bool(psc.get("potential_state_dependent", False)),  # armU
                        backbone=str(psc.get("rgd_backbone", "gat")))
