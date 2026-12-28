"""SMDP-PPO update with stable multi-task weighting and KL monitoring.

Key properties:
* policy/entropy/KL terms are weighted by the number of ready-task actions;
* hyperparameters are read from YAML through :meth:`PPOConfig.from_cfg`;
* minibatch permutations use a trainer-owned seeded RNG;
* PSC trains the critic directly on shaped-return targets;
* approximate KL uses the standard non-negative estimator
  ``(ratio - 1) - log(ratio)`` instead of a signed log-probability difference;
* clip fraction and maximum ratio are logged to diagnose destructive updates;
* actor/critic and coordinator use independent KL early-stop and grad clipping.
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch


@dataclass
class PPOConfig:
    clip: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    ent_coef_end: Optional[float] = None
    lr: float = 3e-4
    lr_end: Optional[float] = None
    anneal_frac: float = 1.0
    max_grad_norm: float = 0.5
    update_epochs: int = 4
    minibatch_epochs: int = 16
    target_kl: float = 0.03
    coord_coef: float = 1.0
    coord_ent_coef: float = 0.005
    coord_lr: float = 3e-4
    coord_lr_end: Optional[float] = 1e-4
    coord_anneal_frac: float = 1.0
    adv_norm: str = "global"  # armU: "global" | "per_episode"

    @classmethod
    def from_cfg(cls, cfg: dict, **overrides):
        """Load PPO settings from ``rl.ppo`` with backward compatibility.

        ``lr_end`` and ``ent_coef_end`` are optional.  When omitted, the
        corresponding quantity stays constant.  ``anneal_frac`` controls what
        fraction of total training is used to linearly reach the end value.
        """
        rl = cfg.get("rl", {})
        p = rl.get("ppo", {})

        def get(name, default):
            return p.get(name, rl.get(name, default))

        lr_end_raw = get("lr_end", None)
        ent_end_raw = get("ent_coef_end", None)
        ia = cfg.get("ia", {})
        kw = dict(
            clip=float(get("clip", 0.2)),
            vf_coef=float(get("vf_coef", 0.5)),
            ent_coef=float(get("ent_coef", 0.01)),
            ent_coef_end=(None if ent_end_raw is None else float(ent_end_raw)),
            lr=float(get("lr", 3e-4)),
            lr_end=(None if lr_end_raw is None else float(lr_end_raw)),
            anneal_frac=float(get("anneal_frac", 1.0)),
            max_grad_norm=float(get("max_grad_norm", 0.5)),
            update_epochs=int(get("update_epochs", 4)),
            minibatch_epochs=int(get("minibatch_epochs", 16)),
            target_kl=float(get("target_kl", 0.03)),
            coord_coef=float(ia.get("coord_coef", 1.0)),
            coord_ent_coef=float(ia.get("coord_ent_coef", 0.005)),
            coord_lr=float(ia.get("coord_lr", 3e-4)),
            coord_lr_end=(None if ia.get("coord_lr_end", 1e-4) is None
                          else float(ia.get("coord_lr_end", 1e-4))),
            coord_anneal_frac=float(ia.get("coord_anneal_frac", 1.0)),
            adv_norm=str(cfg.get("rl", {}).get("adv_norm", "global")),
        )
        kw.update(overrides)
        return cls(**kw)


def ppo_update(policy, optimizer, buffer, cfg: PPOConfig, device,
               rng: Optional[np.random.Generator] = None):
    """Run one PPO update with independent actor/coordinator trust regions.

    Actor/critic and coordinator parameters may share one Adam optimizer for
    checkpoint compatibility, but they no longer share KL early-stop or global
    gradient clipping.  A coordinator KL spike therefore cannot starve the
    actor/critic of its remaining PPO minibatches.
    """
    buffer.normalize_advantages(getattr(cfg, "adv_norm", "global"))
    records = buffer.records
    n = len(records)
    if n == 0:
        return {}

    rng = rng or np.random.default_rng(0)

    actor_params = []
    coord_params = []
    for group in optimizer.param_groups:
        role = group.get("role", "actor")
        target = coord_params if role == "coord" else actor_params
        target.extend(p for p in group["params"] if p.requires_grad)
    if not actor_params and not coord_params:
        actor_params = [p for p in policy.parameters() if p.requires_grad]

    has_coord = bool(coord_params) and hasattr(policy, "evaluate_coordinator")
    actor_active = bool(actor_params)
    coord_active = has_coord

    stats = dict(
        pg_loss=0.0,
        v_loss=0.0,
        entropy=0.0,
        approx_kl=0.0,
        clip_fraction=0.0,
        max_ratio=1.0,
        grad_norm=0.0,  # backward-compatible alias of actor_grad_norm
        actor_grad_norm=0.0,
        coord_grad_norm=0.0,
        n_updates=0,
        actor_updates=0,
        coord_updates=0,
        n_actions=0,
        n_value_records=0,
        stopped_early=False,
        actor_stopped_early=False,
        coord_stopped_early=False,
        coord_pg_loss=0.0,
        coord_entropy=0.0,
        coord_approx_kl=0.0,
        coord_clip_fraction=0.0,
        coord_max_ratio=1.0,
        n_coord_records=0,
    )

    for _ in range(max(int(cfg.update_epochs), 1)):
        if not actor_active and not coord_active:
            break
        order = rng.permutation(n)
        mb_size = max(int(cfg.minibatch_epochs), 1)

        for start in range(0, n, mb_size):
            if not actor_active and not coord_active:
                break

            mb = order[start:start + mb_size]
            optimizer.zero_grad(set_to_none=True)

            pg_sum = torch.zeros((), device=device)
            ent_sum = torch.zeros((), device=device)
            kl_sum = torch.zeros((), device=device)
            clip_sum = torch.zeros((), device=device)
            batch_max_ratio = torch.ones((), device=device)
            n_actions = 0
            v_terms = []

            coord_pg_terms = []
            coord_ent_terms = []
            coord_kl_terms = []
            coord_clip_terms = []
            coord_ratio_terms = []

            for i in mb:
                rec = records[int(i)]
                obs = rec["obs"]
                adv = torch.as_tensor(
                    rec["adv_n"], device=device, dtype=torch.float32
                )

                if actor_active:
                    actions = rec["actions"].to(device)
                    old_logp = rec["logp"].to(device)
                    ret = torch.as_tensor(
                        rec["ret"], device=device, dtype=torch.float32
                    )

                    logp, entropy, value = policy.evaluate(obs, actions)
                    logratio = logp - old_logp
                    ratio = torch.exp(logratio)

                    unclipped = ratio * adv
                    clipped = torch.clamp(
                        ratio, 1.0 - cfg.clip, 1.0 + cfg.clip
                    ) * adv
                    task_loss = -torch.min(unclipped, clipped)

                    pg_sum = pg_sum + task_loss.sum()
                    ent_sum = ent_sum + entropy.sum()
                    with torch.no_grad():
                        approx_kl_task = (ratio - 1.0) - logratio
                        kl_sum = kl_sum + approx_kl_task.sum()
                        clip_sum = clip_sum + (
                            torch.abs(ratio - 1.0) > cfg.clip
                        ).float().sum()
                        if ratio.numel() > 0:
                            batch_max_ratio = torch.maximum(
                                batch_max_ratio, ratio.max()
                            )
                    n_actions += int(task_loss.numel())
                    # For PSC, ret is already the shaped-return target.
                    v_terms.append((value - ret) ** 2)

                if coord_active:
                    coord_record = rec.get("coord_record")
                    if (coord_record and coord_record.get("decisions")
                            and hasattr(policy, "evaluate_coordinator")):
                        coord_logp, coord_entropy, n_decisions = \
                            policy.evaluate_coordinator(obs, coord_record)
                        if n_decisions > 0:
                            old_coord_logp = torch.as_tensor(
                                coord_record.get("old_logp", 0.0),
                                device=device, dtype=torch.float32,
                            )
                            coord_logratio = coord_logp - old_coord_logp
                            coord_ratio = torch.exp(coord_logratio)
                            coord_unclipped = coord_ratio * adv
                            coord_clipped = torch.clamp(
                                coord_ratio, 1.0 - cfg.clip, 1.0 + cfg.clip
                            ) * adv
                            coord_pg_terms.append(-torch.min(
                                coord_unclipped, coord_clipped
                            ))
                            coord_ent_terms.append(coord_entropy)
                            with torch.no_grad():
                                coord_kl_terms.append(
                                    (coord_ratio - 1.0) - coord_logratio
                                )
                                coord_clip_terms.append(
                                    (torch.abs(coord_ratio - 1.0) > cfg.clip).float()
                                )
                                coord_ratio_terms.append(coord_ratio)

            if actor_active and n_actions > 0:
                action_denom = n_actions
                pg_loss = pg_sum / action_denom
                mean_entropy = ent_sum / action_denom
                approx_kl = kl_sum / action_denom
                clip_fraction = clip_sum / action_denom
                v_loss = torch.stack(v_terms).mean()
                actor_loss = (
                    pg_loss
                    + cfg.vf_coef * v_loss
                    - cfg.ent_coef * mean_entropy
                )
            else:
                action_denom = 0
                pg_loss = torch.zeros((), device=device)
                mean_entropy = torch.zeros((), device=device)
                approx_kl = torch.zeros((), device=device)
                clip_fraction = torch.zeros((), device=device)
                v_loss = torch.zeros((), device=device)
                actor_loss = torch.zeros((), device=device)

            if coord_active and coord_pg_terms:
                coord_pg_loss = torch.stack(coord_pg_terms).mean()
                coord_entropy = torch.stack(coord_ent_terms).mean()
                coord_approx_kl = torch.stack(coord_kl_terms).mean()
                coord_clip_fraction = torch.stack(coord_clip_terms).mean()
                coord_max_ratio = torch.stack(coord_ratio_terms).max()
                coord_loss = (
                    cfg.coord_coef * coord_pg_loss
                    - cfg.coord_ent_coef * coord_entropy
                )
            else:
                coord_pg_loss = torch.zeros((), device=device)
                coord_entropy = torch.zeros((), device=device)
                coord_approx_kl = torch.zeros((), device=device)
                coord_clip_fraction = torch.zeros((), device=device)
                coord_max_ratio = torch.ones((), device=device)
                coord_loss = torch.zeros((), device=device)

            # Preserve the historical "step, then test KL" semantics, but make
            # the two branches independent.  A branch that has already stopped
            # contributes no loss and receives no Adam update (grad remains None).
            loss_terms = []
            if actor_active and action_denom > 0:
                loss_terms.append(actor_loss)
            if coord_active and coord_pg_terms:
                loss_terms.append(coord_loss)
            if not loss_terms:
                continue

            total_loss = torch.stack(loss_terms).sum()
            total_loss.backward()

            actor_grad_norm = torch.zeros((), device=device)
            coord_grad_norm = torch.zeros((), device=device)
            if actor_active and action_denom > 0:
                actor_grad_norm = torch.nn.utils.clip_grad_norm_(
                    actor_params, cfg.max_grad_norm
                )
            if coord_active and coord_pg_terms:
                coord_grad_norm = torch.nn.utils.clip_grad_norm_(
                    coord_params, cfg.max_grad_norm
                )
            optimizer.step()
            stats["n_updates"] += 1

            if actor_active and action_denom > 0:
                stats["pg_loss"] += float(pg_loss.item()) * action_denom
                stats["entropy"] += float(mean_entropy.item()) * action_denom
                stats["approx_kl"] += float(approx_kl.item()) * action_denom
                stats["clip_fraction"] += float(clip_fraction.item()) * action_denom
                stats["v_loss"] += float(v_loss.item()) * len(v_terms)
                stats["actor_grad_norm"] += float(
                    torch.as_tensor(actor_grad_norm).item()
                )
                stats["max_ratio"] = max(
                    stats["max_ratio"], float(batch_max_ratio.item())
                )
                stats["n_actions"] += action_denom
                stats["n_value_records"] += len(v_terms)
                stats["actor_updates"] += 1

            if coord_active and coord_pg_terms:
                n_coord = len(coord_pg_terms)
                stats["coord_pg_loss"] += float(coord_pg_loss.item()) * n_coord
                stats["coord_entropy"] += float(coord_entropy.item()) * n_coord
                stats["coord_approx_kl"] += float(coord_approx_kl.item()) * n_coord
                stats["coord_clip_fraction"] += (
                    float(coord_clip_fraction.item()) * n_coord
                )
                stats["coord_grad_norm"] += float(
                    torch.as_tensor(coord_grad_norm).item()
                )
                stats["coord_max_ratio"] = max(
                    stats["coord_max_ratio"], float(coord_max_ratio.item())
                )
                stats["n_coord_records"] += n_coord
                stats["coord_updates"] += 1

            if cfg.target_kl > 0:
                threshold = 1.5 * cfg.target_kl
                if (actor_active and action_denom > 0
                        and float(approx_kl.item()) > threshold):
                    actor_active = False
                    stats["actor_stopped_early"] = True
                if (coord_active and coord_pg_terms
                        and float(coord_approx_kl.item()) > threshold):
                    coord_active = False
                    stats["coord_stopped_early"] = True
                stats["stopped_early"] = bool(
                    stats["actor_stopped_early"] or stats["coord_stopped_early"]
                )

    stats["pg_loss"] /= max(stats["n_actions"], 1)
    stats["entropy"] /= max(stats["n_actions"], 1)
    stats["approx_kl"] /= max(stats["n_actions"], 1)
    stats["clip_fraction"] /= max(stats["n_actions"], 1)
    stats["v_loss"] /= max(stats["n_value_records"], 1)
    stats["actor_grad_norm"] /= max(stats["actor_updates"], 1)
    stats["coord_pg_loss"] /= max(stats["n_coord_records"], 1)
    stats["coord_entropy"] /= max(stats["n_coord_records"], 1)
    stats["coord_approx_kl"] /= max(stats["n_coord_records"], 1)
    stats["coord_clip_fraction"] /= max(stats["n_coord_records"], 1)
    stats["coord_grad_norm"] /= max(stats["coord_updates"], 1)
    stats["grad_norm"] = stats["actor_grad_norm"]
    return stats
