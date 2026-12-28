"""Unsupervised GAT encoder pre-training for the HIA-PSC trunk.

Why this exists
---------------
DTODRL's published pipeline has two stages: (1) an unsupervised GAT encoder
pre-training on 200 graphs with a Feature Loss (Eq. 14) + Structure Loss
(Eq. 15), then (2) PPO with lr = 3e-4 held CONSTANT for 300 iterations, which
converges almost monotonically (8.238 -> 2.397).  Our trunk goes straight from
random initialisation into PPO with a decaying schedule, and its five-seed
spread (2.495 .. 2.966) is four times DTODRL's (2.353 .. 2.451).

So the comparison currently confounds two things: the arbitration mechanism and
the representation budget.  This script removes the confound by giving the
HIA-PSC encoder the *same* unsupervised warm start, after which PPO-vs-PPO is a
fair test of IA.

It reproduces DTODRL's losses exactly (see baselines/strong/dtodrl.py,
``DTODRLArchitecture.pretrain_encoder``):

    feat_loss   = || x - decoder(h) ||^2                     (Eq. 14)
    struct_loss = -mean_{ (i,j) in E } logsigmoid( h_i . h_j ) (Eq. 15)
    loss        = feat_loss + struct_weight * struct_loss

The trainer is *architecture-agnostic*: it builds whatever
``ServerEncoder`` + ``EdgeAwareGAT`` the config asks for, so the same script
serves hidden=64/128/224 arms.
"""
import argparse
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as Fn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from envs.featurizer import F_NODE, F_EDGE, F_SRV            # noqa: E402
from envs.featurizer import Featurizer                       # noqa: E402
from envs.mec_dag_env import MecDagEnv                       # noqa: E402
from models.edge_aware_gat import EdgeAwareGAT               # noqa: E402
from models.server_encoder import ServerEncoder              # noqa: E402
from models.torch_utils import mlp                           # noqa: E402
from utils.config_loader import load_config                  # noqa: E402
from utils.runtime import configure_torch                    # noqa: E402


class EncoderPretrainer(nn.Module):
    """ServerEncoder + EdgeAwareGAT + a linear decoder back to node features."""

    def __init__(self, hidden=64, heads=4, gat_layers=2):
        super().__init__()
        self.srv = ServerEncoder(F_SRV, hidden)
        self.gat = EdgeAwareGAT(F_NODE, F_EDGE, ctx_dim=hidden,
                                hidden=hidden, heads=heads,
                                n_layers=gat_layers)
        self.decoder = mlp([hidden, hidden, F_NODE])

    def forward(self, t):
        _e_edges, _cloud_emb, c_n = self.srv(t["server_feat"], t["cloud_feat"])
        h = self.gat(t["node_feat"], t["edge_index"], t["edge_feat"], c_n)
        return h, self.decoder(h)


def _pack(obs, device):
    """Turn one GraphObs (envs.featurizer.GraphObs) into tensors + adjacency."""
    node_feat = torch.as_tensor(obs.node_feat, dtype=torch.float32, device=device)
    edge_index = torch.as_tensor(obs.edge_index, dtype=torch.long, device=device)
    edge_feat = torch.as_tensor(obs.edge_feat, dtype=torch.float32, device=device)
    server_feat = torch.as_tensor(obs.server_feat, dtype=torch.float32, device=device)
    cloud_feat = torch.as_tensor(obs.cloud_feat, dtype=torch.float32, device=device)

    n = int(node_feat.shape[0])
    adj = torch.zeros((n, n), dtype=torch.bool, device=device)
    if n:
        adj.fill_diagonal_(True)
        if edge_index.numel():
            dst, src = edge_index[0], edge_index[1]
            adj[src, dst] = True
    return dict(node_feat=node_feat, edge_index=edge_index, edge_feat=edge_feat,
                server_feat=server_feat, cloud_feat=cloud_feat), adj


def collect_graphs(cfg, n_graphs, device, verbose=True):
    env = MecDagEnv(cfg, seed=int(cfg.get("seed", 0)))
    featurizer = Featurizer(cfg)
    graphs = []
    for i in range(n_graphs):
        env.reset()
        obs = featurizer(env)
        t, adj = _pack(obs, device)
        if t["node_feat"].shape[0] > 1:
            graphs.append((t, adj))
        if verbose and (i + 1) % 50 == 0:
            print(f"  collected {i + 1}/{n_graphs} graphs", flush=True)
    return graphs


def pretrain(cfg, graphs, epochs, lr, struct_weight, device, verbose=True):
    model = EncoderPretrainer(
        hidden=int(cfg.get("model", {}).get("hidden", 64)),
        heads=int(cfg.get("model", {}).get("heads", 4)),
        gat_layers=int(cfg.get("model", {}).get("gat_layers", 2)),
    ).to(device)
    opt = torch.optim.Adam(
        list(model.srv.parameters())
        + list(model.gat.parameters())
        + list(model.decoder.parameters()),
        lr=lr)
    model.train()
    history = []
    for ep in range(epochs):
        total = 0.0
        for t, adj in graphs:
            h, recon = model(t)
            feat_loss = ((t["node_feat"] - recon) ** 2).sum()

            neigh = adj & ~torch.eye(adj.size(0), dtype=torch.bool, device=device)
            if bool(neigh.any()):
                sim = h @ h.t()
                struct_loss = -Fn.logsigmoid(sim[neigh]).mean()
            else:
                struct_loss = h.new_zeros(())

            loss = feat_loss + struct_weight * struct_loss
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                list(model.srv.parameters()) + list(model.gat.parameters())
                + list(model.decoder.parameters()), 1.0)
            opt.step()
            total += float(loss.item())
        history.append(total / max(len(graphs), 1))
        if verbose and (ep % 10 == 0 or ep == epochs - 1):
            gnorm = sum(float(p.grad.norm()) for p in model.gat.parameters()
                        if p.grad is not None)
            print(f"  pretrain epoch {ep:>3d} loss={history[-1]:.5f} "
                  f"gat_grad={gnorm:.4f}", flush=True)
    model.eval()
    return model, history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/conflict_stress_cost_full_v3.yaml")
    ap.add_argument("--graphs", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--struct-weight", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="outputs/pretrain_encoder/encoder.pt")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
    device = configure_torch(torch, cfg, args.device)

    print(f"[pretrain] config={args.config}", flush=True)
    print(f"[pretrain] graphs={args.graphs} epochs={args.epochs} lr={args.lr} "
          f"struct_weight={args.struct_weight} device={device}", flush=True)

    t0 = time.time()
    graphs = collect_graphs(cfg, args.graphs, device)
    print(f"[pretrain] collected {len(graphs)} graphs in {time.time() - t0:.1f}s",
          flush=True)

    model, history = pretrain(cfg, graphs, args.epochs, args.lr,
                              args.struct_weight, device)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({
        "srv": model.srv.state_dict(),
        "gat": model.gat.state_dict(),
        "hidden": int(cfg.get("model", {}).get("hidden", 64)),
        "heads": int(cfg.get("model", {}).get("heads", 4)),
        "gat_layers": int(cfg.get("model", {}).get("gat_layers", 2)),
        "config": args.config,
        "graphs": len(graphs),
        "epochs": args.epochs,
        "final_loss": history[-1] if history else None,
        "history": history,
    }, args.out)
    print(f"[pretrain] saved {args.out}  final_loss={history[-1]:.5f}", flush=True)


if __name__ == "__main__":
    main()
