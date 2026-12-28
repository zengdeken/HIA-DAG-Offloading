"""Trace one episode epoch by epoch to locate the inflated makespan."""
import sys
sys.path.insert(0, "/root/autodl-tmp/phase4-revised")

import numpy as np
from utils.config_loader import load_config
import realtrace_patch

cfg = load_config("/root/autodl-tmp/phase4-revised/configs/"
                  "conflict_stress_cost_realtrace.yaml")
prov = realtrace_patch.apply_patch(cfg)

from envs.mec_dag_env import MecDagEnv
env = MecDagEnv(cfg, seed=2000003)
env.reset()

print("apps:", [(a.app_id, len(a.nodes), len(a.levels),
                 round(sum(n.cycles for n in a.nodes.values()), 2))
                for a in env.apps])
print("deadlines:", [round(a.deadline, 2) for a in env.apps])
print("ref_times:", [round(a.ref_time, 2) for a in env.apps])

n_epoch = 0
old_t = 0.0
while not env.done and n_epoch < 40:
    ready = env.get_ready_tasks()
    acts = {}
    for tid in ready:
        mask = env.action_mask(tid)
        pick = 0
        for a in range(1, env.n_actions):
            if mask[a]:
                pick = a
                break
        acts[tid] = pick
    t_before = env.t
    _, _, delta, done, info = env.step(acts)
    n_epoch += 1
    proj = info.get("projected_count", 0)
    if n_epoch <= 12 or delta > 20:
        print("epoch %2d: t %.2f -> %.2f  delta %.3f  ready %2d  projected %d  "
              "actions %s" % (n_epoch, t_before, env.t, delta, len(ready), proj,
                              sorted(set(acts.values()))))
    if delta > 60:
        print("   !! large jump; ready tids:", ready[:6])
        for tid in ready[:3]:
            nd = env.tasks[tid]
            print("      task %d cycles %.3f input %.4f status %s"
                  % (tid, nd.cycles, nd.input_size, nd.status))
        break

print("\nfinal t = %.2f, done = %s, epochs = %d" % (env.t, env.done, n_epoch))
print("edge available_time:", [round(e.available_time, 2) for e in env.pool.edges])
print("edge queue_len      :", [e.queue_len(env.t) for e in env.pool.edges])
