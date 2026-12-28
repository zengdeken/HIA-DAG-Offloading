"""Apply the analytic-value-shift (plan B) patch. Idempotent."""
import io
import os
import re
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read(p):
    with io.open(p, "r", encoding="utf-8") as f:
        return f.read()


def write(p, s):
    with io.open(p, "w", encoding="utf-8") as f:
        f.write(s)


def patch_psc(path):
    s = read(path)
    if "analytic_value_shift" in s:
        print("psc.py: already patched")
        return
    shutil.copyfile(path, path + ".bak_shiftB")

    # 1) config field
    s = s.replace(
        "    app_reward_coef: float = 1.0\n",
        "    app_reward_coef: float = 1.0\n"
        "    # Plan B: analytically shift the rollout values by -coef*Phi so that\n"
        "    # delta' == delta (Prop. 3) and the PBRS is a provable no-op for the\n"
        "    # actor update.  Off by default = the historical (biased) behaviour.\n"
        "    analytic_value_shift: bool = False\n",
        1,
    )
    s = s.replace(
        '            app_reward_coef=float(p.get("app_reward_coef", 1.0)),\n',
        '            app_reward_coef=float(p.get("app_reward_coef", 1.0)),\n'
        '            analytic_value_shift=bool(p.get("analytic_value_shift", False)),\n',
        1,
    )

    # 2) add_shaped_episode signature + body
    s = s.replace(
        "def add_shaped_episode(buffer, trace, phis, gamma: float, lam: float,\n"
        "                       coef: float = 1.0):",
        "def add_shaped_episode(buffer, trace, phis, gamma: float, lam: float,\n"
        "                       coef: float = 1.0, analytic_shift: bool = False):",
        1,
    )
    s = s.replace(
        "    rprime = shaped_rewards(trace.rewards, trace.deltas, phis, gamma, coef=coef)\n"
        "    adv, ret = smdp_gae(list(rprime), list(trace.deltas), list(trace.values),\n"
        "                        gamma, lam, last_value=0.0)",
        "    rprime = shaped_rewards(trace.rewards, trace.deltas, phis, gamma, coef=coef)\n"
        "    values = list(trace.values)\n"
        "    if analytic_shift:\n"
        "        # V'(s) = V(s) - coef*Phi(s)  =>  delta' == delta  (Prop. 3).\n"
        "        values = [float(v) - float(coef) * float(p)\n"
        "                  for v, p in zip(values, phis)]\n"
        "    adv, ret = smdp_gae(list(rprime), list(trace.deltas), values,\n"
        "                        gamma, lam, last_value=0.0)",
        1,
    )
    write(path, s)
    print("psc.py: patched")


def patch_trainer(path):
    s = read(path)
    if "analytic_shift=psc_cfg.analytic_value_shift" in s:
        print("psc_trainer.py: already patched")
        return
    shutil.copyfile(path, path + ".bak_shiftB")
    s = s.replace(
        "                    tcfg.lam,\n"
        "                    coef=shaping_coef_active,\n"
        "                )",
        "                    tcfg.lam,\n"
        "                    coef=shaping_coef_active,\n"
        "                    analytic_shift=psc_cfg.analytic_value_shift,\n"
        "                )",
        1,
    )
    write(path, s)
    print("psc_trainer.py: patched")


if __name__ == "__main__":
    patch_psc(os.path.join(ROOT, "algorithms", "psc.py"))
    patch_trainer(os.path.join(ROOT, "algorithms", "psc_trainer.py"))
