"""QMIX and COMA strong baselines for the unified MEC-DAG benchmark.

Both are *credit-assignment* baselines: they share the benchmark's GAT encoder
and pointer action head, so the comparison isolates the multi-agent
credit-assignment rule -- exactly the axis the paper's Related Work frames via
COMA / QMIX / MAPPO.  Neither may see more information than MAPPO does.

QMIX (Rashid et al., ICML 2018)
    Per-ready-task utilities ``Q_i(a)`` are combined by a hypernetwork whose
    weights come from the global state and are constrained non-negative, so
    ``dQ_tot / dQ_i >= 0`` and decentralised ``argmax`` is preserved.

    Two benchmark-specific adaptations, both stated in the fairness protocol:
      * the task set changes every decision epoch, so mixing runs over the
        *current ready set* rather than a fixed agent roster;
      * training uses the shared PPO surrogate (not Q-learning TD targets) so
        the interaction budget and optimiser match every other learned
        baseline.  ``Q_i`` therefore plays the role of an action-value
        *critic*, and the policy is still the shared softmax head.

COMA (Foerster et al., AAAI 2018)
    One centralised ``Q(s, a)``; the counterfactual baseline for task ``i``
    marginalises that task's own action while holding the others fixed::

        A_i = Q(s, a) - sum_{a'} pi_i(a') Q(s, (a_{-i}, a'))

    so no per-task critic is needed.

Both expose ``step`` / ``act_greedy`` / ``evaluate`` like ``models/policies.py``.
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
from torch.distributions import Categorical

from envs.featurizer import F_NODE, F_EDGE, F_SRV, F_GLB
from models.actor_critic import GraphActorCritic
from models.torch_utils import NEG_INF


def _graph_tensors(obs, device) -> Dict[str, torch.Tensor]:
    return dict(
        node_feat=torch.as_tensor(obs.node_feat, device=device),
        edge_index=torch.as_tensor(obs.edge_index, device=device),
        edge_feat=torch.as_tensor(obs.edge_feat, device=device),
        group_id=torch.as_tensor(obs.group_id, device=device),
        ready_idx=torch.as_tensor(obs.ready_idx, device=device),
        ready_mask=torch.as_tensor(obs.ready_mask, device=device),
        server_feat=torch.as_tensor(obs.server_feat, device=device),
        cloud_feat=torch.as_tensor(obs.cloud_feat, device=device),
        global_feat=torch.as_tensor(obs.global_feat, device=device),
        candidate_feat=torch.as_tensor(obs.candidate_feat, device=device),
    )


class _GraphBackbone(nn.Module):
    """Shared GAT trunk + pointer head; identical to the GAT-PPO baseline."""

    def __init__(self, hidden=64, heads=4, gat_layers=2):
        super().__init__()
        self.hidden = hidden
        self.net = GraphActorCritic(F_NODE, F_EDGE, F_SRV, F_GLB,
                                    hidden=hidden, heads=heads,
                                    gat_layers=gat_layers)

    def encode(self, t):
        return self.net.encode(t)

    def logits(self, t, enc):
        h, z, e_edges, cloud_emb, c_n = enc
        return self.net.policy_logits(h, z, e_edges, cloud_emb, c_n,
                                      t["ready_idx"], t["ready_mask"],
                                      t["candidate_feat"])

    def task_context(self, t, enc):
        """[R, 3*hidden] per-ready-task context, matching policy_logits' `o`."""
        h, z, e_edges, cloud_emb, c_n = enc
        R = t["ready_idx"].size(0)
        hr = h.index_select(0, t["ready_idx"])
        zr = z.index_select(0, t["ready_idx"])
        cn = c_n.unsqueeze(0).expand(R, self.hidden)
        return torch.cat([hr, zr, cn], dim=-1)


class QmixPolicy(nn.Module):
    """Monotonic mixing over per-task action values (QMIX, ICML 2018)."""

    name = "qmix"

    def __init__(self, hidden=64, heads=4, gat_layers=2, embed_dim=32):
        super().__init__()
        self.device = "cpu"
        self.hidden = hidden
        self.embed_dim = embed_dim
        self.backbone = _GraphBackbone(hidden, heads, gat_layers)
        self.n_actions = None
        self.utility = None
        self.mix_h = None
        self.mix_w1 = None
        self.mix_w2 = None
        self.mix_out = None

    def _build(self, n_actions: int, glb_dim: int):
        if self.n_actions is not None:
            return
        self.n_actions = int(n_actions)
        ctx = 3 * self.hidden
        # One scalar Q_i(a) per (task, action) pair, not a distribution over
        # actions -- the latter would be a second policy head, not a critic.
        self.utility = nn.Sequential(
            nn.Linear(ctx + self.n_actions, self.hidden), nn.ReLU(),
            nn.Linear(self.hidden, 1),
        )
        # Hypernetwork: global state -> (embedding, per-task weight)
        self.mix_h = nn.Sequential(
            nn.Linear(glb_dim, self.embed_dim), nn.ReLU(),
            nn.Linear(self.embed_dim, self.embed_dim), nn.ReLU(),
        )
        self.mix_w1 = nn.Linear(self.embed_dim, self.embed_dim)
        self.mix_w2 = nn.Linear(self.embed_dim, 1)
        self.mix_out = nn.Linear(self.embed_dim, 1)

    def to_device(self, device):
        self.device = device
        return self.to(device)

    def utilities(self, t, enc):
        """Q_i(a) for every feasible action of every ready task -> [R, A]."""
        o = self.backbone.task_context(t, enc)
        R = o.size(0)
        onehot = torch.eye(self.n_actions, device=o.device).unsqueeze(0)
        onehot = onehot.expand(R, -1, -1)
        o_rep = o.unsqueeze(1).expand(-1, self.n_actions, -1)
        q = self.utility(torch.cat([o_rep, onehot], dim=-1)).squeeze(-1)
        return q.masked_fill(~t["ready_mask"], NEG_INF)

    def mix(self, q_taken, t):
        """Monotonic Q_tot: non-negative task weights over summed utilities."""
        s = t["global_feat"].unsqueeze(0)
        emb = self.mix_h(s)                                   # [1, E]
        w_task = torch.abs(self.mix_w2(torch.abs(self.mix_w1(emb))))  # [1,1]
        bias = self.mix_out(emb)                              # [1, 1]
        return (w_task * q_taken.sum().view(1, 1) + bias).squeeze()

    @torch.no_grad()
    def step(self, obs):
        t = _graph_tensors(obs, self.device)
        enc = self.backbone.encode(t)
        logits = self.backbone.logits(t, enc)
        dist = Categorical(logits=logits)
        a = dist.sample()
        q = self.utilities(t, enc)
        q_taken = q.gather(1, a.unsqueeze(-1)).squeeze(-1)
        actions = {tid: int(a[r].item())
                   for r, tid in enumerate(obs.ready_tids)}
        return actions, a.detach(), q_taken.detach(), float(q_taken.mean().item())

    @torch.no_grad()
    def act_greedy(self, obs):
        t = _graph_tensors(obs, self.device)
        enc = self.backbone.encode(t)
        logits = self.backbone.logits(t, enc)
        a = logits.argmax(dim=-1)
        return {tid: int(a[r].item())
                for r, tid in enumerate(obs.ready_tids)}

    def evaluate(self, obs, actions):
        t = _graph_tensors(obs, self.device)
        enc = self.backbone.encode(t)
        logits = self.backbone.logits(t, enc)
        dist = Categorical(logits=logits)
        q = self.utilities(t, enc).detach()
        q_taken = q.gather(1, actions.unsqueeze(-1)).squeeze(-1)
        return dist.log_prob(actions), dist.entropy(), self.mix(q_taken, t)


class ComaPolicy(nn.Module):
    """Counterfactual multi-agent policy gradients (Foerster et al., AAAI 2018)."""

    name = "coma"

    def __init__(self, hidden=64, heads=4, gat_layers=2):
        super().__init__()
        self.device = "cpu"
        self.hidden = hidden
        self.backbone = _GraphBackbone(hidden, heads, gat_layers)
        self.n_actions = None
        self.critic = None

    def _build(self, n_actions: int, glb_dim: int = None):
        if self.n_actions is not None:
            return
        self.n_actions = int(n_actions)
        ctx = 3 * self.hidden
        self.critic = nn.Sequential(
            nn.Linear(ctx + self.n_actions, self.hidden), nn.ReLU(),
            nn.Linear(self.hidden, self.hidden), nn.ReLU(),
            nn.Linear(self.hidden, 1),
        )

    def to_device(self, device):
        self.device = device
        return self.to(device)

    def q_values(self, t, enc, joint_onehot):
        """Q for every ready task, conditioned on the joint action one-hot."""
        o = self.backbone.task_context(t, enc)
        R = o.size(0)
        jh = joint_onehot.unsqueeze(0).expand(R, -1)
        return self.critic(torch.cat([o, jh], dim=-1)).squeeze(-1)   # [R]

    def counterfactual_advantage(self, t, enc, actions, probs):
        """A_i = Q(s,a) - sum_{a'} pi_i(a') Q(s, (a_{-i}, a'))."""
        R = actions.size(0)
        onehot = torch.eye(self.n_actions, device=actions.device)
        joint = onehot[actions].sum(0)                        # [A]

        q_taken = self.q_values(t, enc, joint)                # [R]
        baseline = torch.zeros(R, device=actions.device)
        for a in range(self.n_actions):
            # Vectorised over tasks: swap each task's own action to `a`.
            j = joint.unsqueeze(0).repeat(R, 1)
            j = j - onehot[actions] + onehot[a].unsqueeze(0)
            qa = self._q_batch(t, enc, j)                     # [R]
            baseline = baseline + probs[:, a] * qa
        return q_taken - baseline

    def _q_batch(self, t, enc, joint_batch):
        """Q(s, joint) for a batch of joint one-hots -> [R]."""
        o = self.backbone.task_context(t, enc)                # [R, ctx]
        return self.critic(torch.cat([o, joint_batch], dim=-1)).squeeze(-1)

    @torch.no_grad()
    def step(self, obs):
        t = _graph_tensors(obs, self.device)
        enc = self.backbone.encode(t)
        logits = self.backbone.logits(t, enc)
        dist = Categorical(logits=logits)
        a = dist.sample()
        probs = dist.probs
        adv = self.counterfactual_advantage(t, enc, a, probs)
        actions = {tid: int(a[r].item())
                   for r, tid in enumerate(obs.ready_tids)}
        return actions, a.detach(), adv.detach(), float(adv.mean().item())

    @torch.no_grad()
    def act_greedy(self, obs):
        t = _graph_tensors(obs, self.device)
        enc = self.backbone.encode(t)
        logits = self.backbone.logits(t, enc)
        a = logits.argmax(dim=-1)
        return {tid: int(a[r].item())
                for r, tid in enumerate(obs.ready_tids)}

    def evaluate(self, obs, actions):
        t = _graph_tensors(obs, self.device)
        enc = self.backbone.encode(t)
        logits = self.backbone.logits(t, enc)
        dist = Categorical(logits=logits)
        adv = self.counterfactual_advantage(t, enc, actions, dist.probs.detach())
        # COMA has no separate V(s): the mean counterfactual advantage plays
        # that role in the shared PPO surrogate, and is detached as a baseline.
        return dist.log_prob(actions), dist.entropy(), adv.detach().mean()
