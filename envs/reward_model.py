"""Application-level cost / reward.

The load-balance term is computed on capacity-normalised edge *and cloud*
utilisation.  This avoids treating an all-cloud schedule as perfectly balanced
simply because every edge happens to be idle.  A small explicit cloud-usage
cost represents monetary/WAN cost and is configurable (``kappa_cloud``).
"""
import math

import numpy as np


def app_cost_and_reward(app, total_energy: float, resource_loads, rw_cfg: dict,
                        cloud_usage_ratio: float = 0.0):
    T_k = app.finish_time - app.arrival_time
    T_hat = T_k / max(app.ref_time, 1e-9)
    E_hat = total_energy / max(app.ref_energy, 1e-9)
    D_k = max(0.0, (T_k - app.deadline) / max(app.deadline, 1e-9))
    loads = np.asarray(resource_loads, dtype=float)
    LB_k = float(loads.std() / (loads.mean() + 1e-9)) if len(loads) else 0.0
    cloud_term = float(np.clip(cloud_usage_ratio, 0.0, 1.0))
    C_k = (rw_cfg["alpha"] * T_hat + rw_cfg["beta"] * E_hat
           + rw_cfg["lambda_ddl"] * D_k + rw_cfg["eta"] * LB_k
           + float(rw_cfg.get("kappa_cloud", 0.0)) * cloud_term)
    R_k = math.exp(-C_k)
    return C_k, R_k, (T_k, T_hat, E_hat, D_k, LB_k, cloud_term)


def team_training_reward(C_k: float, R_k: float, n_apps: int, rw_cfg: dict) -> float:
    """Sparse application-completion training signal.

    ``exp_utility`` preserves the original implementation:
        + exp(-C_k) / K

    ``neg_cost`` (alias ``log_utility``) aligns the RL objective exactly with
    minimising mean application cost:
        - C_k / K = log(exp(-C_k)) / K.

    Keeping both modes makes the objective choice explicit and allows an
    ablation without changing the reported QoS utility ``R_k = exp(-C_k)``.
    """
    K = max(int(n_apps), 1)
    mode = str(rw_cfg.get("train_signal", "exp_utility")).lower()
    if mode == "exp_utility":
        return float(R_k) / K
    if mode in ("neg_cost", "log_utility"):
        return -float(C_k) / K
    raise ValueError(
        f"unknown reward.train_signal={mode!r}; "
        "expected 'exp_utility', 'neg_cost', or 'log_utility'"
    )
