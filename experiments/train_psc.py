"""Train GAT-PPO [+ IA] + PSC with durable logs and checkpoints."""
import argparse
import sys
from pathlib import Path


def _project_root() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in [here, *here.parents]:
        if (candidate / "algorithms").is_dir() and (candidate / "configs").is_dir():
            return candidate
    raise RuntimeError("Could not locate the HGA-SR-MARL project root.")


ROOT = _project_root()
sys.path.insert(0, str(ROOT))

from utils.config_loader import load_config
from utils.logger import JsonlLogger
from utils.seed import set_global_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/conflict.yaml")
    parser.add_argument(
        "--algo",
        default="gat_ppo",
        choices=["gat_ppo", "ppo_flat", "mappo"],
    )
    parser.add_argument(
        "--coordinator", default="learned",
        choices=["none", "ia", "heuristic", "learned"],
        help="none | heuristic/ia (rule arbitration) | learned (stochastic Top-K IA)",
    )
    parser.add_argument("--no-psc", action="store_true")
    parser.add_argument("--iters", type=int, default=None)
    parser.add_argument("--rollout-episodes", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--eval-episodes", type=int, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--env-seed", type=int, default=None,
        help="Pin the TRAINING scenario stream to a fixed seed shared by every "
             "run.  By default the stream follows --seed, so each seed also "
             "trains on a different scenario draw and the observed spread "
             "mixes policy variance with scenario variance.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--log-dir", default="outputs/logs")
    parser.add_argument("--checkpoint-dir", default="outputs/checkpoints")
    parser.add_argument("--resume", default=None)
    parser.add_argument(
        "--pretrained-encoder", default=None,
        help="Unsupervised GAT encoder checkpoint from experiments/pretrain_encoder.py")
    parser.add_argument(
        "--freeze-pretrained", action="store_true",
        help="Freeze the pre-trained encoder during PPO")
    args = parser.parse_args()

    import torch

    from algorithms.ppo import PPOConfig
    from algorithms.psc import PSCConfig
    from algorithms.psc_trainer import train_psc
    from algorithms.trainer import TrainConfig
    from envs.mec_dag_env import MecDagEnv
    from models.policies import build_policy
    from models.potential import build_potential
    from utils.runtime import configure_torch

    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed

    device = configure_torch(torch, cfg, args.device)
    set_global_seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])

    env_seed = int(args.env_seed) if args.env_seed is not None else int(cfg["seed"])
    if env_seed != int(cfg["seed"]):
        print(f"[env] training scenario stream pinned to seed {env_seed} "
              f"(model seed {cfg['seed']})", flush=True)
    env = MecDagEnv(cfg, seed=env_seed)
    env.reset()
    policy = build_policy(args.algo, env, cfg)
    run_name = args.algo
    if args.pretrained_encoder:
        _ck = torch.load(args.pretrained_encoder, map_location=device,
                         weights_only=False)
        policy.net.srv.load_state_dict(_ck["srv"])
        policy.net.gat.load_state_dict(_ck["gat"])
        print(f"[pretrain] loaded encoder {args.pretrained_encoder} "
              f"(hidden={_ck.get('hidden')} layers={_ck.get('gat_layers')} "
              f"loss={_ck.get('final_loss')})", flush=True)
        if args.freeze_pretrained:
            for _mod in (policy.net.srv, policy.net.gat):
                for _p in _mod.parameters():
                    _p.requires_grad = False
            print("[pretrain] encoder FROZEN", flush=True)

    if args.coordinator in ("ia", "heuristic"):
        from coordinators.intention_arbitration import build_coordinator
        policy = build_coordinator(policy, cfg, seed=cfg["seed"])
        run_name += "_heuristic_ia"
    elif args.coordinator == "learned":
        from coordinators.learned_arbitration import build_learned_coordinator
        policy = build_learned_coordinator(policy, cfg, seed=cfg["seed"])
        run_name += "_learned_ia"

    potential = build_potential(cfg)
    psc_cfg = PSCConfig.from_cfg(cfg, enabled=not args.no_psc)
    if psc_cfg.enabled:
        run_name += "_psc"
    run_name += f"_seed{cfg['seed']}"
    if args.pretrained_encoder:
        run_name += "_pt"

    overrides = {}
    for argument_name, config_name in [
        ("iters", "total_iters"),
        ("rollout_episodes", "rollout_episodes"),
        ("eval_every", "eval_every"),
        ("eval_episodes", "eval_episodes"),
        ("checkpoint_every", "checkpoint_every"),
    ]:
        value = getattr(args, argument_name)
        if value is not None:
            overrides[config_name] = value

    train_cfg = TrainConfig.from_cfg(cfg, **overrides)
    logger = JsonlLogger(args.log_dir, run_name)
    checkpoint_dir = Path(args.checkpoint_dir) / run_name

    print(
        f"== training {run_name} on {args.config} "
        f"(seed={cfg['seed']}, iters={train_cfg.total_iters}, "
        f"psc={'on' if psc_cfg.enabled else 'off'}, device={device}) ==",
        flush=True,
    )
    print(f"log: {logger.path}", flush=True)
    print(f"checkpoints: {checkpoint_dir}", flush=True)
    print(f"policy params: {sum(p.numel() for p in policy.parameters()):,}")
    print(f"potential params: {sum(p.numel() for p in potential.parameters()):,}")

    output = train_psc(
        env,
        policy,
        potential,
        cfg,
        tcfg=train_cfg,
        ppo_cfg=PPOConfig.from_cfg(cfg),
        psc_cfg=psc_cfg,
        device=device,
        logger=logger,
        checkpoint_dir=str(checkpoint_dir),
        run_name=run_name,
        resume_path=args.resume,
    )

    print("\n== best validation eval ==")
    for key, value in output["best_eval"].items():
        print(f"   {key:<28} {value:.4f}")
    print("\n== last validation eval ==")
    for key, value in output["last_eval"].items():
        print(f"   {key:<28} {value:.4f}")
    print(f"\nlog written to: {logger.path}")
    print(f"checkpoints written to: {checkpoint_dir}")


if __name__ == "__main__":
    main()
