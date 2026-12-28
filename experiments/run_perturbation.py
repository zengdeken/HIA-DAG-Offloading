"""Node/edge perturbation interpretability experiment (requirements doc S19).

Question: does the frozen GAT-RGD contribution score u_i correlate with the
system's *sensitivity* to task i?  (Claim discipline: correlation with
return/cost sensitivity, NOT causal contribution -- see doc S10.5/S19.)

Protocol
--------
* Frozen Full-v3 policy checkpoints (iter0300) + their frozen potential psi.
* Held-out scenarios: seeds 2000003 + 10000*ep, ep in [0, episodes).
* Per scenario:
    1. generate apps0 deterministically; baseline greedy rollout -> per-app
       costs C_base;
    2. u_i = potential.contributions(obs at s0) on the *unperturbed* obs;
    3. sample nodes at the extremes and middle of the u distribution (top-3,
       bottom-3, 2 random middle; u is extremely top-concentrated, so pure
       quantile sampling ranks float noise instead of signal); perturb
       cycles *= factor; re-rollout -> dC_app = C_pert[app] - C_base[app];
    4. sample edges (seeded); perturb data size *= factor; same bookkeeping;
    5. controls on identical targets: normalized critical_score (HEFT
       upward-rank feature) and pooled MLP-RGD u_mlp (mean over its seeds).
* Statistics: Spearman rank correlation (tie-corrected ranks, no scipy),
  permutation two-sided p-value (shuffle u), bootstrap 95% CI.

Pairing note: every rollout creates a FRESH MecDagEnv seeded to the scenario
and passes apps in, so DAGs *and* server draws are identical across the
baseline/perturbed runs of one scenario (env._episode_count stays 0).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np


def _project_root() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in [here, *here.parents]:
        if (candidate / "algorithms").is_dir() and (candidate / "configs").is_dir():
            return candidate
    raise RuntimeError("Could not locate the MEC-DAG project root.")


ROOT = _project_root()
sys.path.insert(0, str(ROOT))

from utils.config_loader import load_config  # noqa: E402,F401
from utils.seed import make_rng, set_global_seed  # noqa: E402
from envs.mec_dag_env import MecDagEnv  # noqa: E402
from envs.dag_generator import generate_app_batch  # noqa: E402
from envs.featurizer import Featurizer  # noqa: E402
from models.potential import build_potential  # noqa: E402
from experiments.evaluate_paper import (  # noqa: E402
    _torch_load,
    _build_method,
    _restore_schedule,
)


# ---------------------------------------------------------------- statistics
def rankdata_avg(x: np.ndarray) -> np.ndarray:
    """Average ranks with tie correction (equivalent to scipy.stats.rankdata)."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    sx = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def spearman(a, b) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    keep = np.isfinite(a) & np.isfinite(b)
    a, b = a[keep], b[keep]
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    ra, rb = rankdata_avg(a), rankdata_avg(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def perm_pvalue(a, b, n_perm: int = 2000, seed: int = 0) -> float:
    obs = abs(spearman(a, b))
    if not math.isfinite(obs):
        return float("nan")
    rng = np.random.default_rng(seed)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    hit = 0
    for _ in range(n_perm):
        rho = spearman(rng.permutation(a), b)
        if math.isfinite(rho) and abs(rho) >= obs - 1e-12:
            hit += 1
    return float((hit + 1) / (n_perm + 1))


def boot_ci(a, b, n_boot: int = 2000, seed: int = 1):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    keep = np.isfinite(a) & np.isfinite(b)
    a, b = a[keep], b[keep]
    rng = np.random.default_rng(seed)
    n = len(a)
    if n < 5:
        return (float("nan"), float("nan"))
    rhos = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        rho = spearman(a[idx], b[idx])
        if math.isfinite(rho):
            rhos.append(rho)
    if not rhos:
        return (float("nan"), float("nan"))
    return (float(np.percentile(rhos, 2.5)), float(np.percentile(rhos, 97.5)))


# ---------------------------------------------------------------- rollouts
def rollout_episode(eval_cfg, scenario_seed, policy, featurizer, apps):
    """Fresh env per rollout => identical DAGs and servers across a scenario."""
    env = MecDagEnv(eval_cfg, seed=scenario_seed)
    env.reset(apps=copy.deepcopy(apps))
    done = False
    info = {}
    while not done:
        obs = featurizer(env)
        actions = policy.act_greedy(obs)
        _, _, _, done, info = env.step(actions)
    per_app = {int(r["app_id"]): float(r["cost"])
               for r in env.metrics.app_records}
    mean_cost = float(np.mean(list(per_app.values()))) if per_app else float("nan")
    return per_app, mean_cost


def perturb_node(apps0, tid, factor: float):
    apps = copy.deepcopy(apps0)
    for app in apps:
        if tid in app.nodes:
            app.nodes[tid].cycles *= factor
            return apps
    raise KeyError(tid)


def perturb_edge(apps0, edge, factor: float):
    u, v = edge
    apps = copy.deepcopy(apps0)
    for app in apps:
        if (u, v) in app.edges:
            app.edges[(u, v)] *= factor
            return apps
    raise KeyError(edge)


# ---------------------------------------------------------------- main
CSV_FIELDS = [
    "policy_seed", "ep", "kind", "tid", "target", "app_id", "level",
    "u", "u_mlp", "crit", "u_top5_share",
    "C_base_app", "C_pert_app", "dC_app", "dC_mean",
]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--full-glob",
                   default="outputs/full_v3_fixed_seed*/checkpoints/*/*_iter0300.pt")
    p.add_argument("--mlp-glob",
                   default="outputs/abl_mlprgd_seed*/checkpoints/*/*_iter0300.pt")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--test-seed", type=int, default=2_000_003)
    p.add_argument("--node-factor", type=float, default=1.5)
    p.add_argument("--edge-factor", type=float, default=2.0)
    p.add_argument("--n-nodes", type=int, default=6)
    p.add_argument("--n-edges", type=int, default=2)
    p.add_argument("--device", default="cuda")
    p.add_argument("--perm", type=int, default=2000)
    p.add_argument("--limit-full", type=int, default=0,
                   help="use only the first N full checkpoints (0 = all)")
    p.add_argument("--output-dir", default="outputs/perturbation_interp")
    args = p.parse_args()

    import torch

    full_ckpts = sorted(ROOT.glob(args.full_glob))
    if args.limit_full:
        full_ckpts = full_ckpts[: args.limit_full]
    mlp_ckpts = sorted(ROOT.glob(args.mlp_glob))
    if not full_ckpts:
        raise SystemExit(f"no full checkpoints matched {args.full_glob}")
    print(f"full checkpoints ({len(full_ckpts)}): "
          f"{[str(c) for c in full_ckpts]}", flush=True)
    print(f"mlp control checkpoints ({len(mlp_ckpts)})", flush=True)

    out_dir = ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device if torch.cuda.is_available() else "cpu"
    set_global_seed(args.test_seed)

    rows = []
    t_start = time.time()

    for ck_path in full_ckpts:
        ckpt = _torch_load(str(ck_path), "cpu")
        policy_cfg = ckpt["config"]
        iteration = int(ckpt.get("iteration", 300))
        train_seed = int(policy_cfg.get("seed", -1))
        eval_cfg = copy.deepcopy(policy_cfg)
        eval_cfg["seed"] = int(args.test_seed)

        build_env = MecDagEnv(eval_cfg, seed=args.test_seed)
        build_env.reset()
        policy = _build_method("full", build_env, policy_cfg, train_seed)
        policy.load_state_dict(ckpt["policy_state_dict"], strict=True)
        policy.to_device(device)
        _restore_schedule(policy, policy_cfg, iteration, None)
        policy.eval()

        potential = build_potential(policy_cfg)
        potential.load_state_dict(ckpt["potential_state_dict"], strict=True)
        potential.to_device(device)
        potential.eval()

        mlp_pots = []
        for m_path in mlp_ckpts:
            mck = _torch_load(str(m_path), "cpu")
            mp = build_potential(mck["config"])
            mp.load_state_dict(mck["potential_state_dict"], strict=True)
            mp.to_device(device)
            mp.eval()
            mlp_pots.append(mp)

        featurizer = Featurizer(policy_cfg)

        for ep in range(args.episodes):
            scenario_seed = int(args.test_seed + 10_000 * ep)
            apps0 = generate_app_batch(eval_cfg, make_rng(scenario_seed))
            tid2app = {t.tid: a.app_id
                       for a in apps0 for t in a.nodes.values()}

            def run_case(kind, target, apps_pert, app_id, level,
                         u_v, umlp_v, crit_v):
                pert_app, pert_mean = rollout_episode(
                    eval_cfg, scenario_seed, policy, featurizer, apps_pert)
                rows.append(dict(
                    policy_seed=train_seed, ep=ep, kind=kind,
                    tid=(target if kind == "node" else int(target[0])),
                    target=(str(target) if kind == "edge" else ""),
                    app_id=int(app_id), level=int(level),
                    u=u_v, u_mlp=umlp_v, crit=crit_v,
                    u_top5_share=float(u_top5_share),
                    C_base_app=float(base_app_costs[app_id]),
                    C_pert_app=float(pert_app[app_id]),
                    dC_app=float(pert_app[app_id] - base_app_costs[app_id]),
                    dC_mean=float(pert_mean - base_mean),
                ))

            # Baseline rollout.
            base_app_costs, base_mean = rollout_episode(
                eval_cfg, scenario_seed, policy, featurizer, apps0)

            # u_i and controls at s0 (unperturbed observation).
            probe = MecDagEnv(eval_cfg, seed=scenario_seed)
            probe.reset(apps=copy.deepcopy(apps0))
            obs0 = featurizer(probe)
            tids = sorted(probe.tasks.keys())
            with torch.no_grad():
                u_t, _ = potential.contributions(obs0)
            u_vals = u_t.detach().cpu().numpy()
            crit_vals = obs0.node_feat[:, 3].astype(float)
            u_mlp_vals = np.zeros_like(u_vals)
            for mp in mlp_pots:
                with torch.no_grad():
                    um, _ = mp.contributions(obs0)
                u_mlp_vals += um.detach().cpu().numpy()
            if mlp_pots:
                u_mlp_vals /= len(mlp_pots)

            # Node sample: extremes + middle.  The u distribution is extremely
            # top-concentrated (a handful of tasks carry almost all of the
            # potential mass), so pure quantile sampling can miss the mass
            # holders entirely and rank floating-point noise instead.  Take
            # top-3 / bottom-3 by u plus 2 random middle tasks.
            n = len(tids)
            sel_rng = np.random.default_rng(scenario_seed)
            order = np.argsort(u_vals, kind="mergesort")
            n_top = min(3, n)
            n_bot = min(3, n)
            n_mid = min(2, max(0, n - n_top - n_bot))
            top_rows = [int(order[n - 1 - k]) for k in range(n_top)]
            bot_rows = [int(order[k]) for k in range(n_bot)]
            mid_pool = [int(order[k]) for k in range(n_bot, n - n_top)]
            mid_rows = ([mid_pool[i] for i in sel_rng.choice(
                len(mid_pool), size=n_mid, replace=False)]
                if n_mid and mid_pool else [])
            sel_rows = list(dict.fromkeys(bot_rows + mid_rows + top_rows))
            u_sum = float(np.sum(u_vals))
            u_top5_share = (float(np.sum(np.sort(u_vals)[-5:])) / u_sum
                            if u_sum > 0 else float("nan"))
            for row_i in sel_rows:
                tid = tids[row_i]
                run_case(
                    "node", tid,
                    perturb_node(apps0, tid, args.node_factor),
                    tid2app[tid], probe.tasks[tid].level,
                    float(u_vals[row_i]), float(u_mlp_vals[row_i]),
                    float(crit_vals[row_i]))

            # Seeded edge sample (sel_rng created before node sampling).
            all_edges = [(u, v) for a in apps0 for (u, v) in a.edges.keys()]
            n_edges = min(args.n_edges, len(all_edges))
            if all_edges and n_edges > 0:
                for edge in [all_edges[i] for i in sel_rng.choice(
                        len(all_edges), size=n_edges, replace=False)]:
                    run_case(
                        "edge", edge,
                        perturb_edge(apps0, edge, args.edge_factor),
                        tid2app[edge[0]], probe.tasks[edge[0]].level,
                        float("nan"), float("nan"), float("nan"))

            print(f"[seed {train_seed}] ep {ep + 1}/{args.episodes} "
                  f"base_mean={base_mean:.3f} rows={len(rows)} "
                  f"({time.time() - t_start:.0f}s)", flush=True)

    # ------------------------------------------------------------ analysis
    import csv
    csv_path = out_dir / "perturbation_rows.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in CSV_FIELDS})

    def block(subset, label):
        nodes = [r for r in subset if r["kind"] == "node"]
        edges = [r for r in subset if r["kind"] == "edge"]
        u = [r["u"] for r in nodes]
        dc = [r["dC_app"] for r in nodes]
        dcm = [r["dC_mean"] for r in nodes]
        crit = [r["crit"] for r in nodes]
        umlp = [r["u_mlp"] for r in nodes]
        return dict(
            label=label, n_nodes=len(nodes), n_edges=len(edges),
            spearman_u_vs_dC_app=spearman(u, dc),
            ci95=boot_ci(u, dc, n_boot=args.perm),
            perm_p=perm_pvalue(u, dc, n_perm=args.perm),
            spearman_u_vs_dC_mean=spearman(u, dcm),
            spearman_crit_vs_dC_app=spearman(crit, dc),
            spearman_umlp_vs_dC_app=spearman(umlp, dc),
            mean_dC_app_node=float(np.mean(dc)) if dc else float("nan"),
            mean_dC_app_edge=(float(np.mean([r["dC_app"] for r in edges]))
                              if edges else float("nan")),
            pos_dC_rate=float(np.mean([d > 0 for d in dc])) if dc else float("nan"),
            mean_u_top5_share=(float(np.mean([r["u_top5_share"] for r in nodes
                                              if r["kind"] == "node"]))
                               if nodes else float("nan")),
        )

    summary = dict(
        config=vars(args),
        full_checkpoints=[str(c) for c in full_ckpts],
        mlp_checkpoints=[str(c) for c in mlp_ckpts],
        blocks=[],
    )
    for s in sorted({r["policy_seed"] for r in rows}):
        summary["blocks"].append(
            block([r for r in rows if r["policy_seed"] == s], f"seed{s}"))
    summary["blocks"].append(block(rows, "pooled"))

    with open(out_dir / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)

    lines = [
        "Perturbation interpretability (requirements doc S19)",
        f"scenarios={args.episodes} node_factor={args.node_factor} "
        f"edge_factor={args.edge_factor} targets/scenario="
        f"{args.n_nodes}n+{args.n_edges}e",
        "",
        f"{'block':>8} {'n_node':>6} {'rho(u)':>7} {'CI95':>17} {'p':>7} "
        f"{'rho(crit)':>9} {'rho(mlp)':>8} {'pos%':>5} {'edge_dC':>8}",
    ]
    for b in summary["blocks"]:
        ci = b["ci95"]
        lines.append(
            f"{b['label']:>8} {b['n_nodes']:>6} {b['spearman_u_vs_dC_app']:>7.3f} "
            f"[{ci[0]:+.3f},{ci[1]:+.3f}] {b['perm_p']:>7.4f} "
            f"{b['spearman_crit_vs_dC_app']:>9.3f} "
            f"{b['spearman_umlp_vs_dC_app']:>8.3f} "
            f"{100 * b['pos_dC_rate']:>4.0f}% {b['mean_dC_app_edge']:>8.3f}")
    txt = "\n".join(lines)
    with open(out_dir / "summary.txt", "w") as fh:
        fh.write(txt + "\n")
    print("\n" + txt, flush=True)
    print(f"\nrows csv: {csv_path}", flush=True)


if __name__ == "__main__":
    main()
