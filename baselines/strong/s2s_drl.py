"""Seq2Seq-PPO baseline adapted to the unified MEC-DAG benchmark.

Clean-room PyTorch adaptation of the DRLTO/S2S algorithmic structure:
bidirectional recurrent encoder, Luong-style attention, autoregressive decoder,
and PPO. It reuses the host project's environment, reward, action mask,
SMDP-GAE, PPO update, seeds, and evaluation protocol.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from envs.featurizer import F_CAND, F_GLB, F_NODE, F_SRV, GraphObs

NEG_INF = -1.0e9


@dataclass(frozen=True)
class S2SArchitecture:
    """Method-specific architecture parameters.

    Defaults retain the public DRLTO choices that remain meaningful after
    benchmark adaptation: 256 recurrent units, bidirectional encoder,
    attention, two decoder layers, and zero dropout.
    """
    hidden: int = 256
    decoder_layers: int = 2
    action_embed_dim: int = 64
    dropout: float = 0.0


class LayerNormLSTMCell(nn.Module):
    """Layer-normalized LSTM cell for the autoregressive decoder."""
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.x2h = nn.Linear(input_size, 4 * hidden_size, bias=False)
        self.h2h = nn.Linear(hidden_size, 4 * hidden_size, bias=False)
        self.bias = nn.Parameter(torch.zeros(4 * hidden_size))
        self.gate_norm = nn.LayerNorm(4 * hidden_size)
        self.cell_norm = nn.LayerNorm(hidden_size)

    def forward(self, x, state):
        h, c = state
        gates = self.gate_norm(self.x2h(x) + self.h2h(h) + self.bias)
        i, f, g, o = gates.chunk(4, dim=-1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f + 1.0)  # reference forget_bias=1
        g = torch.tanh(g)
        o = torch.sigmoid(o)
        c_new = f * c + i * g
        h_new = o * torch.tanh(self.cell_norm(c_new))
        return h_new, c_new


class S2SDRLPolicy(nn.Module):
    """Bidirectional encoder + attention + autoregressive decoder PPO actor."""
    name = "s2s_drl_mec"

    def __init__(self, n_actions: int, arch: S2SArchitecture | None = None):
        super().__init__()
        self.n_actions = int(n_actions)
        self.arch = arch or S2SArchitecture()
        self.device = "cpu"
        h = self.arch.hidden

        self.dep_dim = 6
        self.resource_ctx_dim = 2 * F_SRV + F_GLB + 2
        self.encoder_input_dim = F_NODE + self.dep_dim + self.resource_ctx_dim

        self.encoder_input = nn.Sequential(
            nn.Linear(self.encoder_input_dim, h), nn.LayerNorm(h), nn.Tanh()
        )
        # DRLTO num_layers=2 + bidirectional encoder => one recurrent layer in
        # each direction in the public implementation.
        self.encoder = nn.LSTM(
            h, h, num_layers=1, bidirectional=True, batch_first=True,
            dropout=0.0,
        )
        self.encoder_norm = nn.LayerNorm(2 * h)
        self.memory_proj = nn.Linear(2 * h, h, bias=False)

        # Forward/backward terminal states seed two decoder layers.
        self.init_h = nn.ModuleList([nn.Linear(h, h), nn.Linear(h, h)])
        self.init_c = nn.ModuleList([nn.Linear(h, h), nn.Linear(h, h)])

        self.action_embedding = nn.Embedding(
            self.n_actions + 1, self.arch.action_embed_dim
        )
        self.start_token = self.n_actions

        decoder_input_dim = self.arch.action_embed_dim + 3 * h
        self.decoder_cells = nn.ModuleList()
        for layer in range(self.arch.decoder_layers):
            in_dim = decoder_input_dim if layer == 0 else h
            self.decoder_cells.append(LayerNormLSTMCell(in_dim, h))

        self.attn_query = nn.Linear(h, h, bias=False)
        self.attn_combine = nn.Sequential(nn.Linear(2 * h, h), nn.Tanh())
        self.vocab_head = nn.Linear(h, self.n_actions)
        self.candidate_head = nn.Sequential(
            nn.Linear(F_CAND, h), nn.Tanh(), nn.Linear(h, 1)
        )
        self.critic = nn.Sequential(
            nn.Linear(2 * h + self.resource_ctx_dim, h),
            nn.Tanh(), nn.Linear(h, 1),
        )

    def to_device(self, device):
        self.device = device
        return self.to(device)

    @torch.no_grad()
    def step(self, obs: GraphObs):
        a, logp, _ent, value, rows = self._decode(obs, None, greedy=False)
        actions = {obs.ready_tids[r]: int(x.item()) for r, x in zip(rows, a)}
        return actions, a.detach(), logp.detach(), float(value.item())

    @torch.no_grad()
    def act_greedy(self, obs: GraphObs) -> Dict[int, int]:
        a, _logp, _ent, _value, rows = self._decode(obs, None, greedy=True)
        return {obs.ready_tids[r]: int(x.item()) for r, x in zip(rows, a)}

    def evaluate(self, obs: GraphObs, actions: torch.Tensor):
        actions = actions.to(self.device, dtype=torch.long)
        _a, logp, entropy, value, _rows = self._decode(
            obs, teacher_actions=actions, greedy=False
        )
        return logp, entropy, value

    def _dependency_features(self, obs: GraphObs) -> np.ndarray:
        n = int(obs.node_feat.shape[0])
        out = np.zeros((n, self.dep_dim), dtype=np.float32)
        if n == 0 or obs.edge_index.shape[1] == 0:
            return out
        dst = np.asarray(obs.edge_index[0], dtype=np.int64)
        src = np.asarray(obs.edge_index[1], dtype=np.int64)
        ef = np.asarray(obs.edge_feat, dtype=np.float32)
        forward = ef[:, 1] > 0.5 if ef.shape[1] >= 2 else np.ones(len(src), bool)
        u, v = src[forward], dst[forward]
        data = ef[forward, 0] if ef.shape[1] else np.ones(len(u), np.float32)
        for uu, vv, dd in zip(u, v, data):
            out[vv, 0] += 1.0
            out[uu, 1] += 1.0
            out[vv, 2] += float(dd)
            out[uu, 3] += float(dd)
        max_deg = max(float(out[:, :2].max()) if n else 1.0, 1.0)
        raw_in, raw_out = out[:, 0].copy(), out[:, 1].copy()
        out[:, 0:2] /= max_deg
        out[:, 4] = out[:, 2] / np.maximum(raw_in, 1.0)
        out[:, 5] = out[:, 3] / np.maximum(raw_out, 1.0)
        return out

    def _resource_context(self, obs: GraphObs) -> np.ndarray:
        if obs.server_feat.shape[0]:
            srv = np.asarray(obs.server_feat, dtype=np.float32)
            srv_mean, srv_max = srv.mean(axis=0), srv.max(axis=0)
        else:
            srv_mean = np.zeros(F_SRV, np.float32)
            srv_max = np.zeros(F_SRV, np.float32)
        free = np.asarray(
            obs.free_slots if obs.free_slots is not None else [], dtype=np.float32
        )
        free_mean = float(free.mean()) if free.size else 0.0
        free_min = float(free.min()) if free.size else 0.0
        return np.concatenate([
            srv_mean, srv_max, np.asarray(obs.global_feat, np.float32),
            np.asarray([free_mean, free_min], np.float32),
        ]).astype(np.float32)

    def _sequence_order(self, obs: GraphObs) -> np.ndarray:
        n = int(obs.node_feat.shape[0])
        if n == 0:
            return np.zeros(0, dtype=np.int64)
        app = np.asarray(obs.app_id, dtype=np.int64)
        depth = np.asarray(obs.node_feat[:, 4], dtype=np.float32)
        crit = np.asarray(obs.node_feat[:, 3], dtype=np.float32)
        idx = np.arange(n, dtype=np.int64)
        return np.lexsort((idx, -crit, depth, app)).astype(np.int64)

    def _ready_decode_rows(self, obs: GraphObs, seq_order: np.ndarray) -> List[int]:
        if len(obs.ready_idx) == 0:
            return []
        pos = {int(node_idx): p for p, node_idx in enumerate(seq_order.tolist())}
        rows = list(range(len(obs.ready_idx)))
        rows.sort(key=lambda r: pos[int(obs.ready_idx[r])])
        return rows

    def _encode(self, obs: GraphObs):
        device = torch.device(self.device)
        seq_order = self._sequence_order(obs)
        dep = self._dependency_features(obs)
        rctx_np = self._resource_context(obs)
        hdim = self.arch.hidden

        if len(seq_order) == 0:
            memory = torch.zeros((0, hdim), device=device)
            raw_memory = torch.zeros((0, 2 * hdim), device=device)
            h_f = h_b = c_f = c_b = torch.zeros(hdim, device=device)
        else:
            rctx = np.repeat(rctx_np[None, :], len(seq_order), axis=0)
            x_np = np.concatenate(
                [obs.node_feat[seq_order], dep[seq_order], rctx], axis=-1
            ).astype(np.float32)
            x = torch.as_tensor(x_np, device=device).unsqueeze(0)
            x = self.encoder_input(x)
            enc, (h_n, c_n) = self.encoder(x)
            raw_memory = self.encoder_norm(enc.squeeze(0))
            memory = self.memory_proj(raw_memory)
            h_f, h_b = h_n[0, 0], h_n[1, 0]
            c_f, c_b = c_n[0, 0], c_n[1, 0]

        enc_h, enc_c = [h_f, h_b], [c_f, c_b]
        states = []
        for layer in range(self.arch.decoder_layers):
            src = layer % 2
            states.append((
                torch.tanh(self.init_h[src](enc_h[src])),
                torch.tanh(self.init_c[src](enc_c[src])),
            ))

        rctx_t = torch.as_tensor(rctx_np, device=device)
        if raw_memory.shape[0]:
            pooled = raw_memory.mean(dim=0)
        else:
            pooled = torch.zeros(2 * hdim, device=device)
        value = self.critic(torch.cat([pooled, rctx_t], dim=-1)).squeeze(-1)
        return seq_order, memory, states, value

    def _attention(self, query: torch.Tensor, memory: torch.Tensor):
        if memory.shape[0] == 0:
            return torch.zeros_like(query)
        q = self.attn_query(query)
        scores = memory @ q
        weights = torch.softmax(scores, dim=0)
        return (weights.unsqueeze(-1) * memory).sum(dim=0)

    def _decode(self, obs: GraphObs, teacher_actions, greedy: bool):
        device = torch.device(self.device)
        seq_order, memory, states, value = self._encode(obs)
        rows = self._ready_decode_rows(obs, seq_order)
        if not rows:
            empty_long = torch.empty(0, dtype=torch.long, device=device)
            empty_float = torch.empty(0, dtype=torch.float32, device=device)
            return empty_long, empty_float, empty_float, value, rows

        # Map original node index -> position in encoded memory.
        seq_pos = {int(node_idx): p for p, node_idx in enumerate(seq_order.tolist())}
        prev_action = torch.tensor(self.start_token, device=device, dtype=torch.long)
        chosen, logps, entropies = [], [], []

        for step_idx, row in enumerate(rows):
            node_idx = int(obs.ready_idx[row])
            task_mem = memory[seq_pos[node_idx]]
            top_h = states[-1][0]
            ctx = self._attention(top_h, memory)
            prev_emb = self.action_embedding(prev_action)

            x = torch.cat([prev_emb, task_mem, ctx, top_h], dim=-1)
            new_states = []
            layer_in = x
            for cell, state in zip(self.decoder_cells, states):
                h_new, c_new = cell(layer_in, state)
                new_states.append((h_new, c_new))
                layer_in = h_new
            states = new_states

            ctx2 = self._attention(states[-1][0], memory)
            dec = self.attn_combine(torch.cat([states[-1][0], ctx2], dim=-1))
            logits = self.vocab_head(dec)

            cand_np = np.asarray(obs.candidate_feat[row], dtype=np.float32)
            cand = torch.as_tensor(cand_np, device=device)
            logits = logits + self.candidate_head(cand).squeeze(-1)

            mask = torch.as_tensor(obs.ready_mask[row], device=device, dtype=torch.bool)
            logits = logits.masked_fill(~mask, NEG_INF)
            dist = Categorical(logits=logits)

            if teacher_actions is not None:
                action = teacher_actions[step_idx]
            elif greedy:
                action = logits.argmax(dim=-1)
            else:
                action = dist.sample()

            chosen.append(action)
            logps.append(dist.log_prob(action))
            entropies.append(dist.entropy())
            prev_action = action

        return (
            torch.stack(chosen), torch.stack(logps), torch.stack(entropies),
            value, rows,
        )


def build_s2s_policy(env, cfg: dict) -> S2SDRLPolicy:
    """Build from checkpoint/config metadata or the faithful defaults."""
    meta = cfg.get("strong_baseline", {}).get("s2s_drl", {})
    arch = S2SArchitecture(
        hidden=int(meta.get("hidden", 256)),
        decoder_layers=int(meta.get("decoder_layers", 2)),
        action_embed_dim=int(meta.get("action_embed_dim", 64)),
        dropout=float(meta.get("dropout", 0.0)),
    )
    return S2SDRLPolicy(env.n_actions, arch=arch)
