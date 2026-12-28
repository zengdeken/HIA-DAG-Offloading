"""On-policy SMDP-PPO trainer with stable evaluation and checkpoints."""
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch

from envs.featurizer import Featurizer
from envs.mec_dag_env import MecDagEnv
from .ppo import PPOConfig, ppo_update
from .rollout_buffer import EpisodeTrace, RolloutBuffer


@dataclass
class TrainConfig:
    total_iters: int = 1000
    rollout_episodes: int = 16
    gamma: float = 0.995
    lam: float = 0.95
    eval_every: int = 25
    eval_episodes: int = 20
    log_every: int = 1
    checkpoint_every: int = 50
    eval_at_start: bool = True

    @classmethod
    def from_cfg(cls, cfg: dict, **overrides):
        rl = cfg.get("rl", {})
        evaluation = cfg.get("evaluation", {})
        checkpoint = cfg.get("checkpoint", {})
        kw = dict(
            gamma=float(rl.get("gamma", 0.995)),
            lam=float(rl.get("lam", rl.get("gae_lambda", 0.95))),
            total_iters=int(rl.get("total_iters", 1000)),
            rollout_episodes=int(rl.get("rollout_episodes", 16)),
            eval_every=int(rl.get("eval_every", 25)),
            eval_episodes=int(rl.get("eval_episodes", 20)),
            log_every=int(rl.get("log_every", 1)),
            checkpoint_every=int(
                checkpoint.get("every", rl.get("checkpoint_every", 50))
            ),
            eval_at_start=bool(evaluation.get("at_start", True)),
        )
        kw.update(overrides)
        return cls(**kw)


def collect_episode(env, policy, featurizer: Featurizer):
    env.reset()
    trace = EpisodeTrace()
    done = False
    info = {}
    while not done:
        obs = featurizer(env)
        actions, sampled_actions, logp, value = policy.step(obs)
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
    return trace, info.get("episode_metrics", {})


@torch.no_grad()
def evaluate(env, policy, featurizer: Featurizer, n_episodes: int,
             reset_sequence: bool = False) -> dict:
    """Greedy evaluation on a deterministic, reusable episode sequence."""
    if reset_sequence and hasattr(env, "_episode_count"):
        env._episode_count = 0

    keys = [
        "makespan",
        "avg_completion_time",
        "weighted_cost",
        "mean_app_reward",
        "app_cost_std",
        "max_app_cost",
        "completion_p90",
        "deadline_violation_ratio",
        "edge_load_balance_cv",
        "resource_load_balance_cv",
        "cloud_usage_ratio",
        "total_energy",
    ]
    acc = {key: [] for key in keys}

    for _ in range(max(int(n_episodes), 1)):
        env.reset()
        done = False
        info = {}
        while not done:
            obs = featurizer(env)
            actions = policy.act_greedy(obs)
            _, _, _, done, info = env.step(actions)

        metrics = info.get("episode_metrics", {})
        for key in keys:
            if key in metrics:
                acc[key].append(metrics[key])

    return {
        key: (float(np.mean(values)) if values else 0.0)
        for key, values in acc.items()
    }


def _scheduled_value(start: float, end: Optional[float], progress: float,
                     anneal_frac: float) -> float:
    """Linearly interpolate until ``anneal_frac`` of training has elapsed."""
    if end is None:
        return float(start)
    if anneal_frac <= 0:
        return float(end)
    k = min(max(progress / anneal_frac, 0.0), 1.0)
    return float(start + k * (end - start))


def _scheduled_value_iter(start: float, end: Optional[float], iteration: int,
                          anneal_iters: int, progress: float,
                          anneal_frac: float) -> float:
    """Use an absolute-step schedule when ``anneal_iters > 0``.

    This makes a shorter run a true prefix of a longer run.  If no absolute
    schedule is configured, the previous fractional behaviour is retained.
    """
    if end is None:
        return float(start)
    if int(anneal_iters) > 0:
        k = min(max((int(iteration) - 1) / max(int(anneal_iters), 1), 0.0), 1.0)
        return float(start + k * (end - start))
    return _scheduled_value(start, end, progress, anneal_frac)


def _evaluation_seed(cfg: dict) -> int:
    """Return a seed shared by all training seeds unless explicitly changed."""
    evaluation = cfg.get("evaluation", {})
    return int(evaluation.get("seed", 1_000_003))


def _checkpoint_payload(policy, optimizer, iteration: int, best_cost: float,
                        best_eval: dict, cfg: dict, ppo_cfg: PPOConfig,
                        env, update_rng: np.random.Generator) -> dict:
    payload = {
        "iteration": int(iteration),
        "policy_state_dict": policy.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_cost": float(best_cost),
        "best_eval": dict(best_eval),
        "config": cfg,
        "ppo_config": asdict(ppo_cfg),
        "numpy_update_rng_state": update_rng.bit_generator.state,
        "torch_rng_state": torch.get_rng_state(),
        "env_episode_count": int(getattr(env, "_episode_count", 0)),
    }
    if torch.cuda.is_available():
        payload["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    if hasattr(policy, "_rng"):
        payload["policy_rng_state"] = policy._rng.bit_generator.state
    return payload


def _save_checkpoint(path: Path, policy, optimizer, iteration: int,
                     best_cost: float, best_eval: dict, cfg: dict,
                     ppo_cfg: PPOConfig, env,
                     update_rng: np.random.Generator) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        _checkpoint_payload(
            policy,
            optimizer,
            iteration,
            best_cost,
            best_eval,
            cfg,
            ppo_cfg,
            env,
            update_rng,
        ),
        tmp_path,
    )
    tmp_path.replace(path)


def _load_checkpoint(path: str, policy, optimizer, env,
                     update_rng: np.random.Generator, device: str):
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # PyTorch < 2.6
        checkpoint = torch.load(path, map_location=device)
    policy.load_state_dict(checkpoint["policy_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if "numpy_update_rng_state" in checkpoint:
        update_rng.bit_generator.state = checkpoint["numpy_update_rng_state"]
    if "torch_rng_state" in checkpoint:
        _ts = checkpoint["torch_rng_state"]
        # Cross-version guard: old checkpoints may carry a numpy-saved state
        # that torch refuses to restore; skipping it only affects the update
        # RNG stream, not the resumed policy/optimizer/iteration.
        try:
            torch.set_rng_state(_ts)
        except (TypeError, RuntimeError):
            print("[resume] torch_rng_state incompatible; skipped", flush=True)
    if torch.cuda.is_available() and "cuda_rng_state_all" in checkpoint:
        try:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state_all"])
        except (TypeError, RuntimeError):
            print("[resume] cuda_rng_state_all incompatible; skipped", flush=True)
    if hasattr(env, "_episode_count"):
        env._episode_count = int(checkpoint.get("env_episode_count", 0))
    if hasattr(policy, "_rng") and "policy_rng_state" in checkpoint:
        try:
            policy._rng.bit_generator.state = checkpoint["policy_rng_state"]
        except (TypeError, ValueError, KeyError):
            print("[resume] policy_rng_state incompatible; skipped", flush=True)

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
        f"clip={stats.get('clip_fraction', 0.0):.3f} "
        f"lr={stats.get('learning_rate', 0.0):.2e} "
        f"entc={stats.get('entropy_coef', 0.0):.4f}"
        + (f" clr={stats.get('coord_learning_rate', 0.0):.2e}"
           f" crec={int(stats.get('n_coord_records', 0))}"
           if hasattr(policy, "coordinator_parameters") else "")
        + f"{eps_str} | "
        f"eval makespan={metrics.get('makespan', 0.0):.3f} "
        f"cost={metrics.get('weighted_cost', 0.0):.3f} "
        f"cloud={metrics.get('cloud_usage_ratio', 0.0):.3f} "
        f"R={metrics.get('mean_app_reward', 0.0):.4f}",
        flush=True,
    )


def train(env, policy, cfg: dict, tcfg: Optional[TrainConfig] = None,
          ppo_cfg: Optional[PPOConfig] = None, device: str = "cpu",
          logger=None, on_eval: Optional[Callable] = None,
          checkpoint_dir: Optional[str] = None,
          run_name: str = "run",
          resume_path: Optional[str] = None) -> dict:
    """Train a policy and optionally save durable best/periodic checkpoints."""
    tcfg = tcfg or TrainConfig.from_cfg(cfg)
    ppo_cfg = ppo_cfg or PPOConfig.from_cfg(cfg)
    featurizer = Featurizer(cfg)

    policy.to_device(device)
    if hasattr(policy, "coordinator_parameters") and hasattr(policy, "policy"):
        coord_params = list(policy.coordinator_parameters())
        coord_ids = {id(p) for p in coord_params}
        actor_params = [p for p in policy.parameters() if id(p) not in coord_ids]
        optimizer = torch.optim.Adam([
            {"params": actor_params, "lr": ppo_cfg.lr, "role": "actor"},
            {"params": coord_params, "lr": ppo_cfg.coord_lr, "role": "coord"},
        ])
    else:
        optimizer = torch.optim.Adam(
            [{"params": list(policy.parameters()), "lr": ppo_cfg.lr, "role": "actor"}]
        )
    update_rng = np.random.default_rng(int(cfg.get("seed", 0)) + 31_337)

    # All training seeds use the same fixed validation sequence by default.
    eval_env = MecDagEnv(cfg, seed=_evaluation_seed(cfg))

    checkpoint_root = Path(checkpoint_dir) if checkpoint_dir else None
    start_iter = 0
    best_cost = float("inf")
    best_eval = {}

    if resume_path:
        start_iter, best_cost, best_eval = _load_checkpoint(
            resume_path,
            policy,
            optimizer,
            env,
            update_rng,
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
        }
        if logger is not None:
            logger.log(dict(kind="eval", iter=0, **initial_eval))
        if on_eval is not None:
            on_eval(0, initial_eval, initial_stats)
        _print_eval(0, initial_stats, initial_eval, policy)

        initial_cost = initial_eval.get("weighted_cost", float("inf"))
        if initial_cost < best_cost:
            best_cost = float(initial_cost)
            best_eval = dict(initial_eval)
            if checkpoint_root is not None:
                _save_checkpoint(
                    checkpoint_root / f"{run_name}_best.pt",
                    policy,
                    optimizer,
                    0,
                    best_cost,
                    best_eval,
                    cfg,
                    ppo_cfg,
                    env,
                    update_rng,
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
        for param_group in optimizer.param_groups:
            if param_group.get("role") == "coord":
                param_group["lr"] = coord_learning_rate
            else:
                param_group["lr"] = learning_rate

        buffer = RolloutBuffer()
        train_returns = []
        for _ in range(tcfg.rollout_episodes):
            trace, _ = collect_episode(env, policy, featurizer)
            buffer.add_episode(trace, tcfg.gamma, tcfg.lam)
            train_returns.append(sum(trace.rewards))

        iter_ppo_cfg = replace(ppo_cfg, ent_coef=entropy_coef)
        stats = ppo_update(
            policy,
            optimizer,
            buffer,
            iter_ppo_cfg,
            device,
            rng=update_rng,
        )
        stats.update(
            iter=iteration,
            train_return=float(np.mean(train_returns)),
            learning_rate=float(learning_rate),
            entropy_coef=float(entropy_coef),
            coord_learning_rate=float(coord_learning_rate),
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
                        optimizer,
                        iteration,
                        best_cost,
                        best_eval,
                        cfg,
                        ppo_cfg,
                        env,
                        update_rng,
                    )

        if (
            checkpoint_root is not None
            and tcfg.checkpoint_every > 0
            and iteration % tcfg.checkpoint_every == 0
        ):
            _save_checkpoint(
                checkpoint_root / f"{run_name}_iter{iteration:04d}.pt",
                policy,
                optimizer,
                iteration,
                best_cost,
                best_eval,
                cfg,
                ppo_cfg,
                env,
                update_rng,
            )
            _save_checkpoint(
                checkpoint_root / f"{run_name}_last.pt",
                policy,
                optimizer,
                iteration,
                best_cost,
                best_eval,
                cfg,
                ppo_cfg,
                env,
                update_rng,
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
            optimizer,
            tcfg.total_iters,
            best_cost,
            best_eval,
            cfg,
            ppo_cfg,
            env,
            update_rng,
        )

    return {
        "eval": last_eval,
        "last_eval": last_eval,
        "best_eval": best_eval,
        "best_cost": best_cost,
        "history": history,
    }
