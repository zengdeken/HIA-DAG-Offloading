"""Alternating trainer for structured PSC + PPO.

The trainer mirrors the stability features of ``algorithms.trainer``:
* one evaluation seed shared by all training seeds;
* learning-rate and entropy schedules;
* durable best/periodic/last checkpoints;
* resumable policy, potential, optimizers, RNG states and environment stream.
"""
from dataclasses import asdict, replace
from pathlib import Path
from typing import Callable, Optional
import math

import numpy as np
import torch

from envs.featurizer import Featurizer
from envs.mec_dag_env import MecDagEnv
from shaping.pbrs import shaping_terms
from .ppo import PPOConfig, ppo_update
from .psc import (
    PSCConfig,
    active_shaping_coef,
    add_posthoc_block_episode,
    add_shaped_episode,
    rgd_update,
)
from .rollout_buffer import EpisodeTrace, RolloutBuffer
from .trainer import (
    TrainConfig,
    _evaluation_seed,
    _scheduled_value,
    _scheduled_value_iter,
    evaluate,
)


def _policy_step_diagnostics(policy) -> dict:
    """Snapshot Full-v3 diagnostics immediately after one coordinator step."""
    out = {}
    fusion = getattr(policy, "last_fusion_diag", None)
    if isinstance(fusion, dict):
        out.update(fusion)
    elif fusion is not None and hasattr(fusion, "as_dict"):
        out.update(fusion.as_dict(prefix="v3_"))

    audit = getattr(policy, "last_cloud_audit", None)
    if isinstance(audit, dict):
        out.update({str(k): float(v) for k, v in audit.items()})

    arb = getattr(policy, "last_stats", None)
    if arb is not None:
        n_ready = max(int(getattr(arb, "n_ready", 0)), 1)
        reroutes = (
            int(getattr(arb, "n_rerouted_local", 0))
            + int(getattr(arb, "n_rerouted_edge", 0))
            + int(getattr(arb, "n_rerouted_cloud", 0))
        )
        out["ia_override_ratio"] = float(reroutes / n_ready)
    return out


def _aggregate_policy_diagnostics(rows) -> dict:
    """Aggregate finite per-decision diagnostics for one PPO iteration."""
    if not rows:
        return {}
    keys = sorted({k for row in rows for k in row})
    out = {}
    for key in keys:
        vals = []
        for row in rows:
            if key not in row:
                continue
            try:
                value = float(row[key])
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                vals.append(value)
        if vals:
            out[key] = float(np.mean(vals))

    # Directly expose how the learned gate responds to low/high contention.
    pairs = []
    for row in rows:
        try:
            p = float(row["v3_ready_pressure"])
            g = float(row["v3_gate_mean"])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(p) and math.isfinite(g):
            pairs.append((p, g))
    if pairs:
        pressure = np.asarray([p for p, _ in pairs], dtype=np.float64)
        gates = np.asarray([g for _, g in pairs], dtype=np.float64)
        median_pressure = float(np.median(pressure))
        low = pressure <= median_pressure
        high = pressure > median_pressure
        out["v3_pressure_split_median"] = median_pressure
        out["v3_gate_low_pressure_mean"] = float(gates[low].mean())
        out["v3_gate_high_pressure_mean"] = (
            float(gates[high].mean()) if np.any(high) else float(gates[low].mean())
        )
        out["v3_diag_steps"] = int(len(pairs))
    return out


def collect_episode_psc(env, policy, potential, featurizer: Featurizer,
                        return_diagnostics: bool = False):
    """Collect one episode and evaluate Phi with frozen contributions.

    ``return_diagnostics`` is opt-in to preserve the historical three-value
    return signature for any external callers.
    """
    env.reset()
    trace = EpisodeTrace()
    done = False
    info = {}
    policy_diag_rows = []

    while not done:
        obs = featurizer(env)
        actions, sampled_actions, logp, value = policy.step(obs)
        if return_diagnostics:
            diag = _policy_step_diagnostics(policy)
            if diag:
                policy_diag_rows.append(diag)
        _, reward, delta, done, info = env.step(actions)
        trace.add(
            obs,
            sampled_actions,
            logp,
            value,
            float(reward),
            float(delta),
            coord_record=getattr(policy, "last_coord_record", None),
        )

    trace.app_rewards = [
        record["R"]
        for record in sorted(
            env.metrics.app_records,
            key=lambda item: item["app_id"],
        )
    ]
    phis = potential.trace_potentials(trace.obs)
    result = (trace, phis, info.get("episode_metrics", {}))
    if return_diagnostics:
        return result + (policy_diag_rows,)
    return result


def _checkpoint_payload(policy, potential, opt_pi, opt_phi,
                        iteration: int, best_cost: float, best_eval: dict,
                        cfg: dict, ppo_cfg: PPOConfig, psc_cfg: PSCConfig,
                        env, pi_rng, phi_rng) -> dict:
    payload = {
        "iteration": int(iteration),
        "policy_state_dict": policy.state_dict(),
        "potential_state_dict": potential.state_dict(),
        "policy_optimizer_state_dict": opt_pi.state_dict(),
        "potential_optimizer_state_dict": opt_phi.state_dict(),
        "best_cost": float(best_cost),
        "best_eval": dict(best_eval),
        "config": cfg,
        "ppo_config": asdict(ppo_cfg),
        "psc_config": asdict(psc_cfg),
        "pi_rng_state": pi_rng.bit_generator.state,
        "phi_rng_state": phi_rng.bit_generator.state,
        "torch_rng_state": torch.get_rng_state(),
        "env_episode_count": int(getattr(env, "_episode_count", 0)),
    }
    if torch.cuda.is_available():
        payload["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    if hasattr(policy, "_rng"):
        payload["policy_rng_state"] = policy._rng.bit_generator.state
    return payload


def _save_checkpoint(path: Path, policy, potential, opt_pi, opt_phi,
                     iteration: int, best_cost: float, best_eval: dict,
                     cfg: dict, ppo_cfg: PPOConfig, psc_cfg: PSCConfig,
                     env, pi_rng, phi_rng) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        _checkpoint_payload(
            policy,
            potential,
            opt_pi,
            opt_phi,
            iteration,
            best_cost,
            best_eval,
            cfg,
            ppo_cfg,
            psc_cfg,
            env,
            pi_rng,
            phi_rng,
        ),
        temporary,
    )
    temporary.replace(path)


def _load_checkpoint(path: str, policy, potential, opt_pi, opt_phi,
                     env, pi_rng, phi_rng, device: str):
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # PyTorch < 2.6
        checkpoint = torch.load(path, map_location=device)
    policy.load_state_dict(checkpoint["policy_state_dict"])
    potential.load_state_dict(checkpoint["potential_state_dict"])
    opt_pi.load_state_dict(checkpoint["policy_optimizer_state_dict"])
    opt_phi.load_state_dict(checkpoint["potential_optimizer_state_dict"])

    if "pi_rng_state" in checkpoint:
        pi_rng.bit_generator.state = checkpoint["pi_rng_state"]
    if "phi_rng_state" in checkpoint:
        phi_rng.bit_generator.state = checkpoint["phi_rng_state"]
    if "torch_rng_state" in checkpoint:
        torch.set_rng_state(checkpoint["torch_rng_state"])
    if torch.cuda.is_available() and "cuda_rng_state_all" in checkpoint:
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state_all"])
    if hasattr(env, "_episode_count"):
        env._episode_count = int(checkpoint.get("env_episode_count", 0))
    if hasattr(policy, "_rng") and "policy_rng_state" in checkpoint:
        policy._rng.bit_generator.state = checkpoint["policy_rng_state"]

    return (
        int(checkpoint.get("iteration", 0)),
        float(checkpoint.get("best_cost", float("inf"))),
        dict(checkpoint.get("best_eval", {})),
    )


def _print_eval(iteration: int, stats: dict, metrics: dict, policy) -> None:
    eps_str = (
        f" eps={policy.epsilon:.3f}"
        if hasattr(policy, "epsilon") else ""
    )
    print(
        f"[iter {iteration:4d}] "
        f"return={stats.get('train_return', 0.0):.4f} "
        f"pg={stats.get('pg_loss', 0.0):.4f} "
        f"v={stats.get('v_loss', 0.0):.4f} "
        f"kl={stats.get('approx_kl', 0.0):.4f} "
        f"ckl={stats.get('coord_approx_kl', 0.0):.4f} "
        f"clip={stats.get('clip_fraction', 0.0):.3f} "
        f"u={int(stats.get('actor_updates', 0))}/{int(stats.get('coord_updates', 0))} "
        f"phi={stats.get('phi_loss', 0.0):.4f} "
        f"r2={stats.get('phi_r2', 0.0):.3f} "
        f"lr={stats.get('learning_rate', 0.0):.2e} "
        f"entc={stats.get('entropy_coef', 0.0):.4f} "
        f"shape={'on' if stats.get('shaping_on', False) else 'off'}"
        f"{eps_str} | "
        f"eval makespan={metrics.get('makespan', 0.0):.3f} "
        f"cost={metrics.get('weighted_cost', 0.0):.3f} "
        f"cloud={metrics.get('cloud_usage_ratio', 0.0):.3f} "
        f"R={metrics.get('mean_app_reward', 0.0):.4f}",
        flush=True,
    )


def train_psc(env, policy, potential, cfg: dict,
              tcfg: Optional[TrainConfig] = None,
              ppo_cfg: Optional[PPOConfig] = None,
              psc_cfg: Optional[PSCConfig] = None,
              device: str = "cpu", logger=None,
              on_eval: Optional[Callable] = None,
              checkpoint_dir: Optional[str] = None,
              run_name: str = "psc_run",
              resume_path: Optional[str] = None) -> dict:
    tcfg = tcfg or TrainConfig.from_cfg(cfg)
    ppo_cfg = ppo_cfg or PPOConfig.from_cfg(cfg)
    psc_cfg = psc_cfg or PSCConfig.from_cfg(cfg)
    featurizer = Featurizer(cfg)

    policy.to_device(device)
    potential.to_device(device)
    if hasattr(policy, "coordinator_parameters") and hasattr(policy, "policy"):
        coord_params = list(policy.coordinator_parameters())
        coord_ids = {id(p) for p in coord_params}
        actor_params = [p for p in policy.parameters() if id(p) not in coord_ids]
        opt_pi = torch.optim.Adam([
            {"params": actor_params, "lr": ppo_cfg.lr, "role": "actor"},
            {"params": coord_params, "lr": ppo_cfg.coord_lr, "role": "coord"},
        ])
    else:
        opt_pi = torch.optim.Adam(
            [{"params": list(policy.parameters()), "lr": ppo_cfg.lr, "role": "actor"}]
        )
    opt_phi = torch.optim.Adam(
        potential.parameters(), lr=psc_cfg.potential_lr
    )

    pi_rng = np.random.default_rng(int(cfg.get("seed", 0)) + 44_401)
    phi_rng = np.random.default_rng(int(cfg.get("seed", 0)) + 44_409)
    eval_env = MecDagEnv(cfg, seed=_evaluation_seed(cfg))

    checkpoint_root = Path(checkpoint_dir) if checkpoint_dir else None
    start_iter = 0
    best_cost = float("inf")
    best_eval = {}

    if resume_path:
        start_iter, best_cost, best_eval = _load_checkpoint(
            resume_path,
            policy,
            potential,
            opt_pi,
            opt_phi,
            env,
            pi_rng,
            phi_rng,
            device,
        )
        print(
            f"Resumed {run_name} from {resume_path} at iteration "
            f"{start_iter}.",
            flush=True,
        )

    history = []
    last_eval = {}

    if tcfg.eval_at_start and start_iter == 0:
        initial_eval = evaluate(
            eval_env,
            policy,
            featurizer,
            tcfg.eval_episodes,
            reset_sequence=True,
        )
        initial_stats = {
            "iter": 0,
            "train_return": 0.0,
            "learning_rate": ppo_cfg.lr,
            "entropy_coef": ppo_cfg.ent_coef,
            "shaping_on": False,
        }
        if logger is not None:
            logger.log(dict(kind="eval", iter=0, **initial_eval))
        if on_eval is not None:
            on_eval(0, initial_eval, initial_stats)
        _print_eval(0, initial_stats, initial_eval, policy)

        best_cost = float(initial_eval.get("weighted_cost", float("inf")))
        best_eval = dict(initial_eval)
        if checkpoint_root is not None:
            _save_checkpoint(
                checkpoint_root / f"{run_name}_best.pt",
                policy,
                potential,
                opt_pi,
                opt_phi,
                0,
                best_cost,
                best_eval,
                cfg,
                ppo_cfg,
                psc_cfg,
                env,
                pi_rng,
                phi_rng,
            )

    for iteration in range(start_iter + 1, tcfg.total_iters + 1):
        progress = (iteration - 1) / max(tcfg.total_iters - 1, 1)
        ia_cfg = cfg.get("ia", {})
        ppo_raw = cfg.get("rl", {}).get("ppo", {})
        actor_anneal_iters = int(ppo_raw.get("anneal_iters", 0))
        coord_anneal_iters = int(ia_cfg.get("coord_anneal_iters", 0))

        if hasattr(policy, "set_iteration") and int(ia_cfg.get("anneal_iters", 0)) > 0:
            policy.set_iteration(iteration)
        elif hasattr(policy, "set_progress"):
            policy.set_progress(progress)

        learning_rate = _scheduled_value_iter(
            ppo_cfg.lr, ppo_cfg.lr_end, iteration, actor_anneal_iters,
            progress, ppo_cfg.anneal_frac,
        )
        entropy_coef = _scheduled_value_iter(
            ppo_cfg.ent_coef, ppo_cfg.ent_coef_end, iteration, actor_anneal_iters,
            progress, ppo_cfg.anneal_frac,
        )
        coord_learning_rate = _scheduled_value_iter(
            ppo_cfg.coord_lr, ppo_cfg.coord_lr_end, iteration,
            coord_anneal_iters, progress, ppo_cfg.coord_anneal_frac,
        )
        for param_group in opt_pi.param_groups:
            if param_group.get("role") == "coord":
                param_group["lr"] = coord_learning_rate
            else:
                param_group["lr"] = learning_rate

        traces = []
        train_returns = []
        policy_diag_rows = []
        for _ in range(tcfg.rollout_episodes):
            trace, _, _, episode_diags = collect_episode_psc(
                env, policy, potential, featurizer, return_diagnostics=True
            )
            traces.append(trace)
            train_returns.append(sum(trace.rewards))
            policy_diag_rows.extend(episode_diags)

        # Shape this on-policy batch with the potential that existed *before*
        # seeing the batch's future returns.  RGD is updated only after the PPO
        # targets have been fixed, so the new potential serves the next batch.
        # This one-iteration lag avoids retrospective/hindsight shaping.
        phi_stats = {}
        shaping_coef_active = active_shaping_coef(iteration, psc_cfg)
        shaping_on = shaping_coef_active > 0.0
        buffer = RolloutBuffer()
        shape_values = []
        for trace in traces:
            if shaping_on and psc_cfg.mode == "posthoc_block":
                terms = add_posthoc_block_episode(
                    buffer, trace, potential, tcfg.gamma, tcfg.lam,
                    coef=shaping_coef_active,
                )
                shape_values.extend(terms)
            elif shaping_on:
                phis = potential.trace_potentials(trace.obs)
                shape_values.extend(
                    shaping_terms(trace.deltas, phis, tcfg.gamma).tolist()
                )
                add_shaped_episode(
                    buffer,
                    trace,
                    phis,
                    tcfg.gamma,
                    tcfg.lam,
                    coef=shaping_coef_active,
                    analytic_shift=psc_cfg.analytic_value_shift,
                )
            else:
                buffer.add_episode(trace, tcfg.gamma, tcfg.lam)

        iter_ppo_cfg = replace(ppo_cfg, ent_coef=entropy_coef)
        stats = ppo_update(
            policy,
            opt_pi,
            buffer,
            iter_ppo_cfg,
            device,
            rng=pi_rng,
        )

        # Fit the potential after PPO finalization.  These parameters are not
        # allowed to rewrite the shaping rewards of the batch that trained them.
        if (
            psc_cfg.enabled
            and iteration % max(psc_cfg.potential_every, 1) == 0
        ):
            phi_stats = rgd_update(
                potential,
                opt_phi,
                traces,
                tcfg.gamma,
                psc_cfg,
                device,
                rng=phi_rng,
            )

        stats.update(
            iter=iteration,
            train_return=float(np.mean(train_returns)),
            shaping_on=bool(shaping_on),
            shaping_coef_active=float(shaping_coef_active),
            learning_rate=float(learning_rate),
            coord_learning_rate=float(coord_learning_rate),
            entropy_coef=float(entropy_coef),
            **phi_stats,
        )
        stats.update(_aggregate_policy_diagnostics(policy_diag_rows))
        if shape_values:
            shape_array = np.asarray(shape_values)
            stats.update(
                shape_mean=float(np.mean(shape_array)),
                shape_std=float(np.std(shape_array)),
                shape_positive_ratio=float(np.mean(shape_array > 0)),
            )

        if tcfg.log_every and iteration % tcfg.log_every == 0:
            history.append(dict(stats))
            if logger is not None:
                logger.log(dict(kind="train", **stats))

        if tcfg.eval_every and iteration % tcfg.eval_every == 0:
            last_eval = evaluate(
                eval_env,
                policy,
                featurizer,
                tcfg.eval_episodes,
                reset_sequence=True,
            )
            record = dict(kind="eval", iter=iteration, **last_eval)
            if hasattr(policy, "epsilon"):
                record["ia_epsilon"] = float(policy.epsilon)
            if logger is not None:
                logger.log(record)
            if on_eval is not None:
                on_eval(iteration, last_eval, stats)
            _print_eval(iteration, stats, last_eval, policy)

            current_cost = last_eval.get("weighted_cost", float("inf"))
            if current_cost < best_cost:
                best_cost = float(current_cost)
                best_eval = dict(last_eval)
                if checkpoint_root is not None:
                    _save_checkpoint(
                        checkpoint_root / f"{run_name}_best.pt",
                        policy,
                        potential,
                        opt_pi,
                        opt_phi,
                        iteration,
                        best_cost,
                        best_eval,
                        cfg,
                        ppo_cfg,
                        psc_cfg,
                        env,
                        pi_rng,
                        phi_rng,
                    )

        if (
            checkpoint_root is not None
            and tcfg.checkpoint_every > 0
            and iteration % tcfg.checkpoint_every == 0
        ):
            _save_checkpoint(
                checkpoint_root / f"{run_name}_iter{iteration:04d}.pt",
                policy,
                potential,
                opt_pi,
                opt_phi,
                iteration,
                best_cost,
                best_eval,
                cfg,
                ppo_cfg,
                psc_cfg,
                env,
                pi_rng,
                phi_rng,
            )
            _save_checkpoint(
                checkpoint_root / f"{run_name}_last.pt",
                policy,
                potential,
                opt_pi,
                opt_phi,
                iteration,
                best_cost,
                best_eval,
                cfg,
                ppo_cfg,
                psc_cfg,
                env,
                pi_rng,
                phi_rng,
            )

    if not last_eval:
        last_eval = evaluate(
            eval_env,
            policy,
            featurizer,
            tcfg.eval_episodes,
            reset_sequence=True,
        )
    if not best_eval:
        best_eval = dict(last_eval)
        best_cost = float(last_eval.get("weighted_cost", float("inf")))

    if checkpoint_root is not None:
        _save_checkpoint(
            checkpoint_root / f"{run_name}_last.pt",
            policy,
            potential,
            opt_pi,
            opt_phi,
            tcfg.total_iters,
            best_cost,
            best_eval,
            cfg,
            ppo_cfg,
            psc_cfg,
            env,
            pi_rng,
            phi_rng,
        )

    return {
        "eval": last_eval,
        "last_eval": last_eval,
        "best_eval": best_eval,
        "best_cost": best_cost,
        "history": history,
    }
