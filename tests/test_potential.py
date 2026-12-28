"""Phase-4 PSC tests (run only when torch is installed, e.g. on the server).

Covers the GAT-RGD potential network, RGD regression, PBRS finalization, the
alternating trainer end-to-end, and a separate real-observation verification of
the converged-value identity stated in Proposition 3.
"""
import numpy as np
import torch

from algorithms.gae import smdp_gae
from algorithms.ppo import PPOConfig
from algorithms.psc import PSCConfig, add_shaped_episode, rgd_update
from algorithms.psc_trainer import collect_episode_psc, train_psc
from algorithms.rollout_buffer import RolloutBuffer
from algorithms.trainer import TrainConfig
from coordinators.intention_arbitration import build_coordinator
from envs.featurizer import Featurizer
from envs.mec_dag_env import MecDagEnv
from models.policies import build_policy
from models.potential import GATPotential, build_potential
from shaping.pbrs import shaped_rewards
from utils.config_loader import load_config


def _setup(seed=0):
    cfg = load_config("configs/conflict.yaml")
    cfg["seed"] = seed
    env = MecDagEnv(cfg, seed=seed)
    env.reset()
    policy = build_policy("gat_ppo", env, cfg)
    potential = build_potential(cfg)
    return env, cfg, policy, potential


def test_potential_outputs_finite_scalar():
    env, cfg, _, potential = _setup()
    obs = Featurizer(cfg)(env)
    val = potential(obs)
    assert val.dim() == 0 and torch.isfinite(val)
    assert isinstance(potential.potential(obs), float)




def test_contribution_mass_matches_team_cost_scale():
    """Structured mass is on the same 1/K scale as the negative-cost return."""
    env, cfg, _, potential = _setup()
    obs = Featurizer(cfg)(env)
    u, aux = potential.contributions(obs)
    k = int(obs.app_id.max()) + 1
    expected = (aux["q"] * aux["c_hat"]).sum() / k
    assert torch.allclose(u.sum(), expected, atol=1e-5)
    assert torch.all((aux["r_hat"] > 0.0) & (aux["r_hat"] < 1.0))
    assert torch.all(aux["c_hat"] >= 0.0)
    assert torch.allclose(aux["c_hat"], -torch.log(aux["r_hat"]), atol=1e-6)


def test_potential_transfers_across_server_count():
    """Same potential params must run at a different M with no modification
    (GAT + server encoder are server-count-agnostic; doc section 20)."""
    _, cfg, _, potential = _setup()
    for M in (2, 3, 5):
        c = load_config("configs/conflict.yaml")
        c["env"]["n_edges"] = M
        env = MecDagEnv(c, seed=1)
        env.reset()
        obs = Featurizer(c)(env)
        val = potential(obs)
        assert torch.isfinite(val), f"potential failed at M={M}"


def test_rgd_update_runs_and_reduces_loss():
    env, cfg, policy, potential = _setup()
    feat = Featurizer(cfg)
    traces = []
    for _ in range(3):
        tr, _, _ = collect_episode_psc(env, policy, potential, feat)
        traces.append(tr)
    opt = torch.optim.Adam(potential.parameters(), lr=1e-2)
    pcfg = PSCConfig(potential_epochs=2, potential_minibatch=16)
    s1 = rgd_update(potential, opt, traces, cfg["rl"]["gamma"], pcfg, "cpu")
    assert s1["phi_samples"] > 0 and np.isfinite(s1["phi_loss"])
    # several more updates should not increase the loss on the same data
    for _ in range(5):
        s2 = rgd_update(potential, opt, traces, cfg["rl"]["gamma"], pcfg, "cpu")
    assert s2["phi_loss"] <= s1["phi_loss"] + 1e-3


def test_add_shaped_episode_builds_valid_records():
    env, cfg, policy, potential = _setup()
    feat = Featurizer(cfg)
    tr, phis, _ = collect_episode_psc(env, policy, potential, feat)
    buf = RolloutBuffer()
    add_shaped_episode(buf, tr, phis, cfg["rl"]["gamma"], 0.95, coef=1.0)
    assert len(buf) == len(tr.rewards)
    for rec in buf.records:
        assert np.isfinite(rec["adv"]) and np.isfinite(rec["ret"])


def test_pbrs_advantage_invariance_on_real_trace():
    """On a real collected trace: smdp_gae(shaped r, V-Phi) advantages equal
    smdp_gae(raw r, V) advantages (Proposition 3, empirical)."""
    env, cfg, policy, potential = _setup()
    feat = Featurizer(cfg)
    tr, phis, _ = collect_episode_psc(env, policy, potential, feat)
    gamma, lam = cfg["rl"]["gamma"], 0.95
    V = list(tr.values)
    Vp = [v - p for v, p in zip(V, phis)]
    rprime = shaped_rewards(tr.rewards, tr.deltas, phis, gamma, coef=1.0)
    adv, _ = smdp_gae(list(tr.rewards), list(tr.deltas), V, gamma, lam, 0.0)
    adv_p, _ = smdp_gae(list(rprime), list(tr.deltas), Vp, gamma, lam, 0.0)
    assert np.allclose(adv, adv_p, atol=1e-6)


def test_train_psc_smoke_with_ia():
    env, cfg, policy, potential = _setup()
    torch.manual_seed(0)
    coord = build_coordinator(policy, cfg, seed=0)
    tcfg = TrainConfig(total_iters=3, rollout_episodes=2,
                       eval_every=3, eval_episodes=1, log_every=1)
    pcfg = PSCConfig(enabled=True, warmup_iters=1, potential_epochs=1,
                     potential_minibatch=16)
    out = train_psc(env, coord, potential, cfg, tcfg=tcfg, ppo_cfg=PPOConfig(),
                    psc_cfg=pcfg, device="cpu")
    assert "eval" in out and np.isfinite(out["eval"]["makespan"])


def test_train_psc_disabled_matches_phase3_path():
    """enabled=False must run the raw-reward path without error (recovers the
    Phase-3 behaviour through the same trainer, for the ablation)."""
    env, cfg, policy, potential = _setup()
    torch.manual_seed(0)
    tcfg = TrainConfig(total_iters=2, rollout_episodes=2,
                       eval_every=2, eval_episodes=1, log_every=1)
    pcfg = PSCConfig(enabled=False)
    out = train_psc(env, policy, potential, cfg, tcfg=tcfg, ppo_cfg=PPOConfig(),
                    psc_cfg=pcfg, device="cpu")
    assert np.isfinite(out["eval"]["makespan"])



def test_rgd_negative_cost_target_has_same_sign_as_potential():
    """With neg-cost training, both Monte-Carlo target and Phi must be <= 0."""
    env, cfg, policy, potential = _setup(seed=13)
    cfg["reward"]["train_signal"] = "neg_cost"
    env = MecDagEnv(cfg, seed=13)
    feat = Featurizer(cfg)
    tr, phis, _ = collect_episode_psc(env, policy, potential, feat)
    from algorithms.gae import discounted_return
    target = discounted_return(tr.rewards, tr.deltas, cfg["rl"]["gamma"])
    assert np.all(target <= 1e-9)
    assert np.all(np.asarray(phis) <= 1e-9)
