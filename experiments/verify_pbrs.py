"""Numeric verification of PBRS Theorem 1 / Prop 2 / Prop 3 on REAL rollouts.

Three advantage variants are computed from the same trajectory:

  adv0  : plain SMDP-GAE with (r, V)                       -- no shaping
  advB  : correct PBRS -- shaped rewards AND analytically shifted values
          V'(s) = V(s) - coef*Phi(s)                        -- must equal adv0
  advC  : the implementation we actually shipped -- shaped rewards but
          UNSHIFTED rollout values                          -- the deviation

Prop 3 predicts  advB == adv0  to machine precision for ANY Phi (it does not
require the critic to be converged, because the shift is analytic).  advC is
therefore the exact pseudo-signal that our implementation injects into the
policy gradient.  Because the PPO policy-gradient term is linear in the
advantage, |advC - adv0| / std(adv0) is an upper bound on the relative
perturbation of the actor gradient.

Usage:
  python experiments/verify_pbrs.py \
      --checkpoint outputs/armT_score128x3_seed0/ckpt/.../*_iter0300.pt \
      --episodes 8 --coef 0.5 --output outputs/dumps/pbrs_verify.json
"""
import argparse
import copy
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())

from algorithms.gae import smdp_gae                      # noqa: E402
from algorithms.psc import PSCConfig, active_shaping_coef  # noqa: E402
from envs.featurizer import Featurizer                   # noqa: E402
from envs.mec_dag_env import MecDagEnv                   # noqa: E402
from experiments.evaluate_paper import (                 # noqa: E402
    _build_method, _restore_schedule, _torch_load)
from models.potential import build_potential             # noqa: E402
from shaping.pbrs import (                               # noqa: E402
    shaping_terms, time_discounted_shaping_sum)
from utils.config_loader import load_config              # noqa: E402
from utils.runtime import configure_torch                # noqa: E402
from utils.seed import set_global_seed                   # noqa: E402


def rollout(env, policy, featurizer):
    """One episode with SAMPLED actions (training-time behaviour)."""
    env.reset()
    obs_l, val_l, rew_l, dlt_l = [], [], [], []
    done = False
    while not done:
        obs = featurizer(env)
        actions, _sampled, _logp, value = policy.step(obs)
        obs_l.append(obs)
        val_l.append(float(value))
        _, r, delta, done, _info = env.step(actions)
        rew_l.append(float(r))
        dlt_l.append(float(delta))
    return obs_l, val_l, rew_l, dlt_l


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config", default=None)
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--test-seed", type=int, default=2_000_003)
    p.add_argument("--coef", type=float, default=None,
                   help="shaping coef; default = active_shaping_coef(iter)")
    p.add_argument("--device", default="auto")
    p.add_argument("--output", default="outputs/dumps/pbrs_verify.json")
    args = p.parse_args()

    import torch

    ckpt = _torch_load(args.checkpoint, "cpu")
    policy_cfg = copy.deepcopy(ckpt["config"])
    eval_cfg = load_config(args.config) if args.config else copy.deepcopy(policy_cfg)
    iteration = int(ckpt.get("iteration", 0))
    train_seed = int(policy_cfg.get("seed", -1))

    psc_cfg = PSCConfig.from_cfg(policy_cfg)
    coef = args.coef if args.coef is not None else active_shaping_coef(iteration, psc_cfg)
    tcfg = policy_cfg["rl"]
    gamma, lam = float(tcfg["gamma"]), float(tcfg["gae_lambda"])

    eval_cfg["seed"] = int(args.test_seed)
    device = configure_torch(torch, policy_cfg, args.device)
    set_global_seed(args.test_seed)

    build_env = MecDagEnv(eval_cfg, seed=args.test_seed)
    build_env.reset()
    policy = _build_method("full", build_env, policy_cfg, train_seed)
    policy.load_state_dict(ckpt["policy_state_dict"], strict=True)
    policy.to_device(device)
    _restore_schedule(policy, policy_cfg, iteration, None)
    policy.eval()

    potential = build_potential(policy_cfg)
    potential.load_state_dict(ckpt["potential_state_dict"])
    potential.to_device(device)
    potential.eval()

    featurizer = Featurizer(policy_cfg)
    env = MecDagEnv(eval_cfg, seed=args.test_seed)

    rows = []
    for ep in range(args.episodes):
        obs_l, val_l, rew_l, dlt_l = rollout(env, policy, featurizer)
        phis = potential.trace_potentials(obs_l)
        N = len(rew_l)

        adv0, ret0 = smdp_gae(rew_l, dlt_l, val_l, gamma, lam, last_value=0.0)
        rprime = np.asarray(rew_l) + coef * shaping_terms(dlt_l, phis, gamma)
        vshift = np.asarray(val_l) - coef * np.asarray(phis)
        advB, _retB = smdp_gae(list(rprime), dlt_l, list(vshift), gamma, lam,
                               last_value=0.0)
        advC, _retC = smdp_gae(list(rprime), dlt_l, val_l, gamma, lam,
                               last_value=0.0)

        prop2_lhs = time_discounted_shaping_sum(dlt_l, phis, gamma)
        dbias = advC - adv0
        corr = (float(np.corrcoef(dbias, adv0)[0, 1])
                if np.std(dbias) > 1e-12 and np.std(adv0) > 1e-12 else 0.0)
        rows.append(dict(
            ep=ep, epochs=N,
            bias_mean=float(np.mean(dbias)), bias_std=float(np.std(dbias)),
            bias_corr_adv0=corr,
            adv0_std_within=float(np.std(adv0)),
            adv0_mean_within=float(np.mean(adv0)),
            phi0=float(phis[0]), phi_last=float(phis[-1]),
            prop2_lhs=float(prop2_lhs), prop2_rhs=float(-phis[0]),
            max_abs_advB_minus_adv0=float(np.max(np.abs(advB - adv0))),
            max_abs_advC_minus_adv0=float(np.max(np.abs(advC - adv0))),
            mean_abs_advC_minus_adv0=float(np.mean(np.abs(advC - adv0))),
            std_adv0=float(np.std(adv0)),
            mean_abs_adv0=float(np.mean(np.abs(adv0))),
            sum_r=float(np.sum(rew_l)),
            sum_shaping=float(np.sum(coef * shaping_terms(dlt_l, phis, gamma))),
        ))

    # ---- aggregate ----
    def agg(key):
        return float(np.mean([r[key] for r in rows]))

    std0 = float(np.mean([r["std_adv0"] for r in rows]))
    bias = agg("mean_abs_advC_minus_adv0")
    out = dict(
        checkpoint=args.checkpoint, iteration=iteration,
        episodes=args.episodes, coef=coef,
        gamma=gamma, gae_lambda=lam,
        phi0_mean=agg("phi0"),
        prop2_max_error=float(np.max([abs(r["prop2_lhs"] - r["prop2_rhs"])
                                      for r in rows])),
        advB_max_abs_diff=float(np.max([r["max_abs_advB_minus_adv0"] for r in rows])),
        advC_max_abs_diff=float(np.max([r["max_abs_advC_minus_adv0"] for r in rows])),
        advC_mean_abs_diff=bias,
        adv0_std_mean=std0,
        adv0_abs_mean=agg("mean_abs_adv0"),
        relative_bias=bias / max(std0, 1e-12),
        relative_bias_vs_abs=agg("mean_abs_advC_minus_adv0") / max(agg("mean_abs_adv0"), 1e-12),
        epochs_mean=agg("epochs"),
        episode_return_mean=agg("sum_r"),
        shaping_mass_mean=agg("sum_shaping"),
        per_episode=rows,
    )

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)

    print("=" * 72)
    print("PBRS verification on real rollouts  (iter %d, %d episodes)" %
          (iteration, args.episodes))
    print("  coef = %.3f   gamma = %.4f   gae_lambda = %.3f" % (coef, gamma, lam))
    print("  mean Phi(s_0) = %+.4f   (mean episode return = %+.4f)"
          % (out["phi0_mean"], out["episode_return_mean"]))
    print("-" * 72)
    print("  Prop 2  sum gamma^t F  vs  -Phi(s_0):  max err = %.3e"
          % out["prop2_max_error"])
    print("  Prop 3  |adv_shifted - adv_plain|  :  max = %.3e   <-- must be ~0"
          % out["advB_max_abs_diff"])
    print("  SHIPPED |adv_current - adv_plain|  :  max = %.3e   mean = %.3e"
          % (out["advC_max_abs_diff"], out["advC_mean_abs_diff"]))
    print("  adv scale: std = %.4f, mean|adv| = %.4f"
          % (out["adv0_std_mean"], out["adv0_abs_mean"]))
    print("  RELATIVE BIAS vs std(adv) = %.1f%%   (gradient bound, linear in adv)"
          % (100.0 * out["relative_bias"]))
    print("  bias structure: mean %.4f, within-episode std %.4f, corr(bias,adv) %+.3f"
          % (agg("bias_mean"), agg("bias_std"), agg("bias_corr_adv0")))
    print("  adv0 within-episode: mean %+.4f, std %.4f"
          % (agg("adv0_mean_within"), agg("adv0_std_within")))
    print("  bias_std / adv0_std_within = %.2fx"
          % (agg("bias_std") / max(agg("adv0_std_within"), 1e-12)))
    print("=" * 72)
    print("wrote " + args.output)


if __name__ == "__main__":
    main()
