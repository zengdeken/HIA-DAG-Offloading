"""Potential-based Structural Credit (PSC)."""
from dataclasses import dataclass
from typing import Optional

import numpy as np

from algorithms.gae import smdp_gae, discounted_return
from shaping.pbrs import shaped_rewards


@dataclass
class PSCConfig:
    enabled: bool = True
    potential_lr: float = 3e-4
    potential_epochs: int = 4
    potential_minibatch: int = 4      # trajectories per RGD minibatch
    potential_every: int = 2
    warmup_iters: int = 30
    shaping_ramp_iters: int = 50
    shaping_coef: float = 0.5
    app_reward_coef: float = 1.0
    # Plan B: analytically shift the rollout values by -coef*Phi so that
    # delta' == delta (Prop. 3) and the PBRS is a provable no-op for the
    # actor update.  Off by default = the historical (biased) behaviour.
    analytic_value_shift: bool = False
    # "pbrs": proposed PSC (potential differencing, node-completion release).
    # "posthoc_block": MARLM-SR-MEC transfer / Post-hoc SR ablation — the RGD
    # block mass is distributed over decision epochs after the episode, by
    # learned layer weights and a uniform within-layer split.
    mode: str = "pbrs"

    @classmethod
    def from_cfg(cls, cfg: dict, **ov):
        p = cfg.get("psc", {})
        kw = dict(
            enabled=bool(p.get("enabled", True)),
            potential_lr=float(p.get("potential_lr", 3e-4)),
            potential_epochs=int(p.get("potential_epochs", 4)),
            potential_minibatch=int(p.get("potential_minibatch", 4)),
            potential_every=int(p.get("potential_every", 2)),
            warmup_iters=int(p.get("warmup_iters", 30)),
            shaping_ramp_iters=int(p.get("shaping_ramp_iters", 50)),
            shaping_coef=float(p.get("shaping_coef", 0.5)),
            app_reward_coef=float(p.get("app_reward_coef", 1.0)),
            analytic_value_shift=bool(p.get("analytic_value_shift", False)),
            mode=str(p.get("mode", "pbrs")),
        )
        kw.update(ov)
        return cls(**kw)


def active_shaping_coef(iteration: int, cfg: PSCConfig) -> float:
    """PSC coefficient used at a training iteration.

    PBRS is kept off during the potential warm-up, then linearly ramped to the
    configured coefficient.  This avoids the critic-target discontinuity of an
    abrupt 0 -> lambda_sr switch without analytically cancelling the shaping
    signal itself.
    """
    if not cfg.enabled or iteration <= cfg.warmup_iters:
        return 0.0
    if cfg.shaping_ramp_iters <= 0:
        return float(cfg.shaping_coef)
    progress = (iteration - cfg.warmup_iters) / float(cfg.shaping_ramp_iters)
    return float(cfg.shaping_coef) * min(max(progress, 0.0), 1.0)


def add_shaped_episode(buffer, trace, phis, gamma: float, lam: float,
                       coef: float = 1.0, analytic_shift: bool = False):
    """Finalize a trajectory using PBRS rewards and the rollout critic values.

    Crucially, the rollout values are *not* analytically shifted by ``-coef*Phi``.
    The critic is instead trained toward the shaped return and must learn the
    shaped value function from data.  Therefore PSC can alter early TD/GAE
    errors and provide temporal credit while Proposition 3 remains the
    asymptotic consistency statement for a converged shaped critic.
    """
    rprime = shaped_rewards(trace.rewards, trace.deltas, phis, gamma, coef=coef)
    values = list(trace.values)
    if analytic_shift:
        # V'(s) = V(s) - coef*Phi(s)  =>  delta' == delta  (Prop. 3).
        values = [float(v) - float(coef) * float(p)
                  for v, p in zip(values, phis)]
    adv, ret = smdp_gae(list(rprime), list(trace.deltas), values,
                        gamma, lam, last_value=0.0)
    for n in range(len(trace.rewards)):
        buffer.records.append(dict(
            obs=trace.obs[n], actions=trace.actions[n], logp=trace.logp[n],
            adv=float(adv[n]), ret=float(ret[n]),
            coord_record=(getattr(trace, "coord_records", [])[n] if getattr(trace, "coord_records", []) else None)))


def posthoc_block_terms(trace, potential) -> list:
    """MARLM-SR-MEC transfer: per-epoch post-hoc layer-block synthetic reward.

    The episode-start block mass of each application
    ``M_k = (1/K) q_k C_hat_k`` is distributed over its layers by the learned
    ``omega_{k,l}`` and split uniformly within each layer (no node-level beta).
    Each decided task's share is credited to the decision epoch where the task
    was in the ready set.  The total synthetic mass equals ``|Phi(s_0)|`` of
    the PBRS variant (Proposition 2), so the two modes differ only in release
    timing (app-level post-hoc vs node-completion) and granularity (layer
    blocks vs node contributions), which is exactly the claimed PSC delta.
    """
    import torch

    with torch.no_grad():
        _, aux = potential.contributions(trace.obs[0])
        q = aux["q"].detach().cpu()
        c_hat = aux["c_hat"].detach().cpu()
        omega = aux["omega"].detach().cpu()
        group_app = aux["group_app"].detach().cpu()
        group_id = torch.as_tensor(trace.obs[0].group_id, dtype=torch.long)
        # Per-group block mass M_k * omega_{k,l}; uniform split inside layer.
        group_mass = (q.index_select(0, group_app)
                      * c_hat.index_select(0, group_app) * omega)
        sizes = torch.zeros(group_mass.numel())
        sizes.index_add_(0, group_id, torch.ones(group_id.numel()))
        share = (group_mass / sizes.clamp_min(1.0)).index_select(0, group_id)
        share = share / max(float(q.numel()), 1.0)
        share = share.numpy()

    terms = []
    for obs in trace.obs:
        idx = np.asarray(obs.ready_idx, dtype=np.int64)
        terms.append(float(share[idx].sum()) if idx.size else 0.0)
    return terms


def add_posthoc_block_episode(buffer, trace, potential, gamma: float,
                              lam: float, coef: float = 1.0) -> list:
    """Finalize a trajectory with post-hoc layer-block rewards (MARLM-SR-MEC).

    The critic is trained directly on the shaped return without any analytical
    potential offset, matching the original post-hoc assignment, which carries
    no policy-invariance guarantee — that is the methodological gap the
    proposed PBRS formulation closes.
    """
    terms = posthoc_block_terms(trace, potential)
    rprime = [r + coef * t for r, t in zip(trace.rewards, terms)]
    adv, ret = smdp_gae(list(rprime), list(trace.deltas), list(trace.values),
                        gamma, lam, last_value=0.0)
    for n in range(len(trace.rewards)):
        buffer.records.append(dict(
            obs=trace.obs[n], actions=trace.actions[n], logp=trace.logp[n],
            adv=float(adv[n]), ret=float(ret[n]),
            coord_record=(getattr(trace, "coord_records", [])[n] if getattr(trace, "coord_records", []) else None)))
    return terms


def rgd_update(potential, optimizer, traces, gamma: float, cfg: PSCConfig,
               device, rng: Optional[np.random.Generator] = None) -> dict:
    """Fit the structured remaining-cost potential ``Phi(s_n) ~= G_n``.

    The environment now trains on sparse negative cost, so discounted return
    ``G_n`` is non-positive. ``Phi`` is also non-positive by construction.
    Matching their signs prevents the RGD gate from collapsing toward zero.

    The complete trajectory is evaluated together so layer/node contributions
    are frozen from its initial observation, exactly as required by PSC.
    """
    import torch

    valid = [tr for tr in traces if len(tr.rewards) > 0]
    if not valid:
        return dict(phi_loss=0.0, phi_samples=0, phi_r2=0.0)
    rng = rng or np.random.default_rng(0)
    mb = max(1, int(cfg.potential_minibatch))
    loss_acc, phi_acc, app_acc, n_steps = 0.0, 0.0, 0.0, 0

    for _ in range(cfg.potential_epochs):
        order = rng.permutation(len(valid))
        for start in range(0, len(valid), mb):
            batch = [valid[i] for i in order[start:start + mb]]
            optimizer.zero_grad()
            losses, phi_losses, app_losses = [], [], []
            for tr in batch:
                pred, aux = potential.trace_values(tr.obs, return_aux=True)
                target = torch.as_tensor(
                    discounted_return(tr.rewards, tr.deltas, gamma),
                    device=device, dtype=torch.float32)
                phi_loss = ((pred - target) ** 2).mean()
                app_loss = pred.new_zeros(())
                if getattr(tr, "app_rewards", None):
                    app_t = torch.as_tensor(tr.app_rewards, device=device,
                                            dtype=torch.float32)
                    n = min(app_t.numel(), aux["r_hat"].numel())
                    if n:
                        app_loss = ((aux["r_hat"][:n] - app_t[:n]) ** 2).mean()
                loss = phi_loss + cfg.app_reward_coef * app_loss
                losses.append(loss); phi_losses.append(phi_loss)
                app_losses.append(app_loss)
            total = torch.stack(losses).mean()
            total.backward()
            torch.nn.utils.clip_grad_norm_(potential.parameters(), 1.0)
            optimizer.step()
            loss_acc += float(total.item())
            phi_acc += float(torch.stack(phi_losses).mean().item())
            app_acc += float(torch.stack(app_losses).mean().item())
            n_steps += 1

    # Validation diagnostics on the same on-policy batch (for logging only).
    ys, ps, y0s, p0s = [], [], [], []
    with torch.no_grad():
        for tr in valid:
            pred = potential.trace_values(tr.obs).detach().cpu().numpy()
            target = discounted_return(tr.rewards, tr.deltas, gamma)
            ps.extend(pred.tolist()); ys.extend(target.tolist())
            if len(pred):
                p0s.append(float(pred[0])); y0s.append(float(target[0]))
    y = np.asarray(ys, dtype=float); p = np.asarray(ps, dtype=float)
    ss_res = float(((y - p) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    if len(y) > 1 and np.std(y) > 1e-12 and np.std(p) > 1e-12:
        corr = float(np.corrcoef(y, p)[0, 1])
    else:
        corr = 0.0
    p0_abs = float(np.mean(np.abs(p0s))) if p0s else 0.0
    y0_abs = float(np.mean(np.abs(y0s))) if y0s else 0.0
    phi0_target_ratio = p0_abs / max(y0_abs, 1e-12)
    return dict(phi_loss=loss_acc / max(n_steps, 1),
                phi_reg_loss=phi_acc / max(n_steps, 1),
                app_reward_loss=app_acc / max(n_steps, 1),
                phi_samples=len(y), phi_r2=float(r2), phi_corr=corr,
                phi_mean=float(p.mean()) if len(p) else 0.0,
                phi_target_mean=float(y.mean()) if len(y) else 0.0,
                phi0_abs_mean=p0_abs, phi0_target_abs_mean=y0_abs,
                phi0_target_ratio=float(phi0_target_ratio))
