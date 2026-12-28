"""Validate the real-trace configuration with meaningful policies.

Two policies are probed:
  local_only   -- everything on the device (lower bound, no offloading)
  greedy_fast  -- each ready task goes to whichever feasible node minimises
                  transmit + execute time (a sane heuristic, like a simplified
                  HEFT with current queue estimates)

A usable parameterisation must show local_only violating deadlines *more* than
greedy_fast, with neither saturating at 0% or 100%.
"""
import sys
sys.path.insert(0, "/root/autodl-tmp/phase4-revised")

import numpy as np
from utils.config_loader import load_config
import realtrace_patch

CFG = "/root/autodl-tmp/phase4-revised/configs/conflict_stress_cost_realtrace.yaml"


def estimate(task, action, env):
    """Rough completion estimate for (task, action)."""
    if action == 0:
        return task.cycles / env.cfg["device"]["f_local"]
    if action <= env.M:
        e = env.pool.edges[action - 1]
        return task.input_size / max(e.bandwidth, 1e-9) + task.cycles / e.f
    c = env.pool.cloud
    return (c.backhaul + task.input_size / max(c.wan_bw, 1e-9)
            + task.cycles / c.f)


def rollout(env, policy, episodes):
    rows = []
    for _ in range(episodes):
        env.reset()
        done, info = False, {}
        while not done:
            acts = {}
            load = {a: 0.0 for a in range(env.n_actions)}
            for tid in env.get_ready_tasks():
                mask = env.action_mask(tid)
                if policy == "local_only":
                    acts[tid] = 0
                    load[0] += estimate(env.tasks[tid], 0, env)
                else:
                    # capacity-aware greedy: score = own cost + queue already
                    # committed at that node in this epoch (the herd-effect
                    # remedy, hand-coded)
                    best, best_t = 0, float("inf")
                    for a in range(env.n_actions):
                        if not mask[a]:
                            continue
                        t = estimate(env.tasks[tid], a, env) + load[a]
                        if t < best_t:
                            best, best_t = a, t
                    acts[tid] = best
                    load[best] += estimate(env.tasks[tid], best, env)
            _, _, _, done, info = env.step(acts)
        m = info.get("episode_metrics", {})
        rows.append((m.get("deadline_violation_ratio", np.nan),
                     m.get("makespan", np.nan),
                     m.get("weighted_cost", np.nan),
                     m.get("cloud_usage_ratio", np.nan)))
    a = np.array(rows, dtype=float)
    return np.nanmean(a, axis=0), np.nanstd(a, axis=0)


def main(episodes=6):
    cfg = load_config(CFG)
    prov = realtrace_patch.apply_patch(cfg)
    print("provider:", prov.summary())

    from envs.mec_dag_env import MecDagEnv
    env = MecDagEnv(cfg, seed=2000003)
    env.reset()

    frame = float(np.median(prov._up_bytes)) / 1e6
    print("\n[physics] frame %.4f MB" % frame)
    print("   access %.3f MB/s -> %.4f s" % (prov.access_mbps(),
                                             frame / prov.access_mbps()))
    print("   WAN    %.4f MB/s -> %.2f s" % (prov.wan_mbps(),
                                             frame / prov.wan_mbps()))
    print("   node speeds GHz  :", ["%.2f" % e.f for e in env.pool.edges],
          "| device %.2f" % cfg["device"]["f_local"])
    cyc = prov.sample_cycles_gcycle(5000)
    print("   task compute p50 %.3f Gcycle" % np.median(cyc))

    print("\n[rollouts, %d episodes]" % episodes)
    for pol in ["local_only", "greedy_fast"]:
        mean, sd = rollout(env, pol, episodes)
        print("   %-12s viol %.3f+-%.3f | makespan %7.2f | cost %8.2f | cloud %.3f"
              % (pol, mean[0], sd[0], mean[1], mean[2], mean[3]))

    print()
    print("Expected: local_only violates MORE than greedy_fast, and neither")
    print("saturates at 0% or 100% -> offloading has measurable value and the")
    print("metric still discriminates.")


if __name__ == "__main__":
    main()
