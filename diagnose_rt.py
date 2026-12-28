"""Diagnose why the real-trace arm saturates at 100% deadline violation."""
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

print("=== configured values ===")
print("deadline_tightness :", cfg["env"]["deadline_tightness"])
print("f_local            :", cfg["device"]["f_local"])
print("f_edge_range       :", cfg["servers"]["f_edge_range"])
print("queue_limit        :", cfg["servers"]["queue_limit"])
print("p50_gcycle target  :", cfg["env"].get("realtrace_p50_gcycle"))

print("\n=== per-app structure after patch ===")
for app in env.apps[:2]:
    cyc = np.array([n.cycles for n in app.nodes.values()])
    tin = np.array([n.input_size for n in app.nodes.values()])
    print("app %d: %d tasks, %d layers" % (app.app_id, len(cyc), len(app.levels)))
    print("   cycles Gcycle  : min %.3f p50 %.3f max %.3f total %.2f"
          % (cyc.min(), np.median(cyc), cyc.max(), cyc.sum()))
    print("   input MB       : p50 %.4f" % np.median(tin))
    print("   ref_time       : %.2f s   deadline %.2f s  (tightness %.2f)"
          % (app.ref_time, app.deadline, app.deadline / max(app.ref_time, 1e-9)))
    print("   deadline/ref   : %.2f" % (app.deadline / max(app.ref_time, 1e-9)))

print("\n=== edge node capacities after patch ===")
for e in env.pool.edges:
    print("   edge %d: f=%.2f GHz  bw=%.3f MB/s (=%.0f Mbps)"
          % (e.sid, e.f, e.bandwidth, e.bandwidth * 8))
print("   cloud: f=%.1f GHz  wan=%.4f MB/s (=%.0f kbps)  backhaul=%.2f s"
      % (env.pool.cloud.f, env.pool.cloud.wan_bw,
         env.pool.cloud.wan_bw * 8000, env.pool.cloud.backhaul))

print("\n=== task-level feasibility of a single task ===")
app = env.apps[0]
tid = sorted(app.nodes)[0]
n = app.nodes[tid]
print("   task %d: %.3f Gcycle, input %.4f MB" % (tid, n.cycles, n.input_size))
print("   local  : %.3f s" % (n.cycles / cfg["device"]["f_local"]))
for e in env.pool.edges:
    tx = n.input_size / max(e.bandwidth, 1e-9)
    ex = n.cycles / e.f
    print("   edge %d : tx %.4f s + exec %.4f s = %.4f s"
          % (e.sid, tx, ex, tx + ex))
print("   app deadline = %.2f s" % app.deadline)

print("\n=== how many tasks can even meet the deadline? ===")
tot, ok_local, ok_any = 0, 0, 0
for ap in env.apps:
    for nd in ap.nodes.values():
        tot += 1
        if nd.cycles / cfg["device"]["f_local"] <= ap.deadline:
            ok_local += 1
        best = nd.cycles / cfg["device"]["f_local"]
        for e in env.pool.edges:
            best = min(best, nd.input_size / max(e.bandwidth, 1e-9)
                       + nd.cycles / e.f)
        if best <= ap.deadline:
            ok_any += 1
print("   tasks total            : %d" % tot)
print("   feasible on device     : %d (%.1f%%)" % (ok_local, 100*ok_local/tot))
print("   feasible on some node  : %d (%.1f%%)" % (ok_any, 100*ok_any/tot))
print()
print("NOTE: the deadline-violation metric is computed on APPLICATION")
print("completion; a single infeasible task forces violation.")
