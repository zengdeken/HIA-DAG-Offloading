"""Graph featurization: environment state -> numpy arrays.

Besides graph/server features, every ready task now receives an
``action-conditional`` feature block for local, each edge and cloud.  It exposes
estimated communication, queueing, execution and energy cost, including where
predecessor data currently resides.  This fixes an observability hole that made
"always choose one location" policies much easier to learn than data-aware
placement.
"""
from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from .task_graph import READY, RUNNING, FINISHED, WAITING

# Existing first 10 columns are kept stable for backward compatibility.
# [cycles, input, output, crit, depth, slack,
#  waiting, ready, running, finished,
#  loc_none, loc_device, loc_edge, loc_cloud,
#  predecessor_data_on_device, predecessor_data_on_edge,
#  predecessor_data_on_cloud]
F_NODE = 17
F_EDGE = 3
F_SRV = 5
F_GLB = 4
# [comm, wait, exec, total, energy, same-location-data-ratio, occupancy]
F_CAND = 7

_STATUS = {WAITING: 6, READY: 7, RUNNING: 8, FINISHED: 9}


@dataclass
class GraphObs:
    node_feat: np.ndarray
    edge_index: np.ndarray
    edge_feat: np.ndarray
    group_id: np.ndarray
    app_id: np.ndarray
    ready_idx: np.ndarray
    ready_tids: List[int]
    ready_mask: np.ndarray
    server_feat: np.ndarray
    cloud_feat: np.ndarray
    global_feat: np.ndarray
    n_actions: int
    free_slots: np.ndarray = None
    cloud_free_slots: int = None
    candidate_feat: np.ndarray = None       # [R, M+2, F_CAND]
    cand_deadline: np.ndarray = None        # [R, 2] post-decision & current app slack (optional aux)
    cand_local_press: np.ndarray = None     # [R, 1] owning app's device queue pressure (optional aux)


class Featurizer:
    def __init__(self, cfg: dict):
        self.f_local_ref = float(cfg["device"]["f_local"])
        env_cfg = cfg["env"]
        self.cfg = cfg
        self.c_scale = float(env_cfg["cycles_range"][1])
        self.in_scale = float(env_cfg["input_size_range"][1])
        self.out_scale = float(env_cfg["edge_data_range"][1])
        self.data_scale = float(env_cfg["edge_data_range"][1])
        self.f_scale = max(float(cfg["servers"]["f_edge_range"][1]),
                           float(cfg["servers"]["cloud"]["f_cloud"]))
        self.bw_scale = max(float(cfg["servers"]["bw_edge_range"][1]),
                            float(cfg["servers"]["cloud"]["wan_bw"]),
                            float(cfg["servers"]["inter_edge_bw"]))
        self.q_scale = float(max(cfg["servers"]["queue_limit"],
                                 cfg["servers"]["cloud"].get("queue_limit", 1)))
        # Conservative normalisers; clipping protects against outliers.
        min_f = min(float(cfg["device"]["f_local"]),
                    float(cfg["servers"]["f_edge_range"][0]),
                    float(cfg["servers"]["cloud"]["f_cloud"]))
        min_bw = min(float(cfg["servers"]["bw_edge_range"][0]),
                     float(cfg["servers"]["cloud"]["wan_bw"]),
                     float(cfg["servers"]["inter_edge_bw"]))
        self.time_scale = max(1e-6, self.c_scale / min_f + self.data_scale / min_bw)
        self.energy_scale = max(1e-6,
            self.c_scale * float(cfg["device"]["e_local_per_gcycle"]))

    def __call__(self, env) -> GraphObs:
        tasks = env.tasks
        tids = sorted(tasks.keys())
        idx_of = {tid: i for i, tid in enumerate(tids)}
        N, M, A = len(tids), env.M, env.n_actions

        node_feat = np.zeros((N, F_NODE), dtype=np.float32)
        group_id = np.zeros(N, dtype=np.int64)
        app_id = np.zeros(N, dtype=np.int64)
        max_crit = max(max((n.critical_score for n in tasks.values()), default=1.0), 1e-6)

        group_lookup: Dict[tuple, int] = {}
        for tid in tids:
            n = tasks[tid]
            app = env.app_of[tid]
            i = idx_of[tid]
            depth_frac = n.level / max(app.n_layers - 1, 1)
            # Task-specific slack: remaining application budget minus this
            # node's HEFT-style upward rank.  The previous app-level slack was
            # identical for every ready task of an application and therefore
            # could not help arbitration distinguish urgent critical-path work
            # from non-critical siblings.
            remaining_cp = float(n.critical_score)
            slack = (app.deadline - env.t - remaining_cp) / max(app.ref_time, 1e-6)
            f = node_feat[i]
            f[0] = n.cycles / self.c_scale
            f[1] = n.input_size / self.in_scale
            f[2] = n.output_size / self.out_scale
            f[3] = n.critical_score / max_crit
            f[4] = depth_frac
            f[5] = np.clip(slack, -2.0, 2.0)
            f[_STATUS[n.status]] = 1.0
            if n.location is None:
                f[10] = 1.0
            elif n.location[0] == "dev":
                f[11] = 1.0
            elif n.location[0] == "edge":
                f[12] = 1.0
            elif n.location[0] == "cloud":
                f[13] = 1.0

            # Data-weighted predecessor-location distribution. Sources own
            # their input on the device before execution.
            data_by_kind = {"dev": 0.0, "edge": 0.0, "cloud": 0.0}
            if not app.preds[tid]:
                data_by_kind["dev"] += float(n.input_size)
            for p in app.preds[tid]:
                loc = tasks[p].location
                if loc is not None:
                    data_by_kind[loc[0]] += float(app.edges[(p, tid)])
            total = sum(data_by_kind.values())
            if total > 0:
                f[14] = data_by_kind["dev"] / total
                f[15] = data_by_kind["edge"] / total
                f[16] = data_by_kind["cloud"] / total

            app_id[i] = n.app_id
            key = (n.app_id, n.level)
            if key not in group_lookup:
                group_lookup[key] = len(group_lookup)
            group_id[i] = group_lookup[key]

        src, dst, efeat = [], [], []
        for app in env.apps:
            for (u, v), data in app.edges.items():
                iu, iv = idx_of[u], idx_of[v]
                ds = data / self.data_scale
                src.append(iu); dst.append(iv); efeat.append([ds, 1.0, 0.0])
                src.append(iv); dst.append(iu); efeat.append([ds, 0.0, 1.0])
        if src:
            edge_index = np.stack([np.asarray(dst, dtype=np.int64),
                                   np.asarray(src, dtype=np.int64)], axis=0)
            edge_feat = np.asarray(efeat, dtype=np.float32)
        else:
            edge_index = np.zeros((2, 0), dtype=np.int64)
            edge_feat = np.zeros((0, F_EDGE), dtype=np.float32)

        ready_tids = sorted(env.get_ready_tasks())
        ready_idx = np.asarray([idx_of[t] for t in ready_tids], dtype=np.int64)
        ready_mask = np.stack([env.action_mask(t) for t in ready_tids], axis=0) \
            if ready_tids else np.zeros((0, A), dtype=bool)

        candidate_feat = np.zeros((len(ready_tids), A, F_CAND), dtype=np.float32)
        for r, tid in enumerate(ready_tids):
            for a in range(A):
                est = env.estimate_action(tid, a)
                candidate_feat[r, a, 0] = np.clip(est["comm_time"] / self.time_scale, 0, 5)
                candidate_feat[r, a, 1] = np.clip(est["queue_wait"] / self.time_scale, 0, 5)
                candidate_feat[r, a, 2] = np.clip(est["exec_time"] / self.time_scale, 0, 5)
                candidate_feat[r, a, 3] = np.clip(est["total_time"] / self.time_scale, 0, 8)
                candidate_feat[r, a, 4] = np.clip(est["energy"] / self.energy_scale, 0, 5)
                candidate_feat[r, a, 5] = est["same_data_ratio"]
                candidate_feat[r, a, 6] = np.clip(est["occupancy"], 0, 2)

        srv_raw = env.pool.features(env.t)
        server_feat = np.zeros((M, F_SRV), dtype=np.float32)
        if M:
            server_feat[:, 0] = srv_raw[:, 0] / self.f_scale
            server_feat[:, 1] = srv_raw[:, 1] / self.q_scale
            server_feat[:, 2] = srv_raw[:, 2] / self.bw_scale
            server_feat[:, 3] = srv_raw[:, 3]
            server_feat[:, 4] = 0.0
        cloud = env.pool.cloud
        cloud_feat = np.asarray([
            cloud.f / self.f_scale,
            cloud.queue_len(env.t) / self.q_scale,
            cloud.wan_bw / self.bw_scale,
            cloud.utilization(env.t),
            1.0,
        ], dtype=np.float32)
        free_slots = np.asarray(env.pool.capacities(env.t), dtype=np.int64)
        cloud_free_slots = int(env.pool.cloud_capacity(env.t))

        n_total = max(N, 1)
        n_fin = sum(1 for n in tasks.values() if n.status == FINISHED)
        progress = n_fin / n_total
        n_ready_frac = len(ready_tids) / n_total
        ref = sum(a.ref_time for a in env.apps) / max(len(env.apps), 1)
        time_frac = np.clip(env.t / max(ref, 1e-6), 0, 8)
        all_utils = [float(x) for x in srv_raw[:, 3]] if M else []
        all_utils.append(cloud.utilization(env.t))
        mean_util = float(np.mean(all_utils)) if all_utils else 0.0
        global_feat = np.asarray(
            [progress, n_ready_frac, time_frac, mean_util], dtype=np.float32)

        # Deadline-slack aux features (2 per ready task), computed exactly as
        # in the F_CAND=9 experiment (kept for the DTODRL fairness arm and any
        # coordinator-side switch); the 7-dim candidate_feat is untouched so
        # legacy checkpoints keep loading.
        cand_dl = np.zeros((len(ready_tids), 2), dtype=np.float32)
        cand_lp = np.zeros((len(ready_tids), 1), dtype=np.float32)
        for r, tid in enumerate(ready_tids):
            node0 = tasks[tid]
            app0 = env.app_of[tid]
            w_self = float(node0.cycles) / max(float(self.f_local_ref), 1e-9)
            rest_cp = max(float(node0.critical_score) - w_self, 0.0)
            est = env.estimate_action(tid, 0)
            est_end = env.t + est["total_time"]
            post_slack = (app0.deadline - est_end - rest_cp) / max(app0.ref_time, 1e-6)
            slack_now = (app0.deadline - env.t - float(node0.critical_score))                 / max(app0.ref_time, 1e-6)
            cand_dl[r, 0] = np.clip(post_slack, -2.0, 2.0)
            cand_dl[r, 1] = np.clip(slack_now, -2.0, 2.0)
            # Owning application's device queue pressure: queued + running
            # local tasks over the app's task count, normalized.
            dev = env.pool.devices[app0.app_id]
            n_local = float(dev.queue_len(env.t))
            cand_lp[r, 0] = np.clip(n_local / max(len(app0.nodes), 1), 0.0, 1.5)

        return GraphObs(
            node_feat=node_feat, edge_index=edge_index, edge_feat=edge_feat,
            group_id=group_id, app_id=app_id, ready_idx=ready_idx,
            ready_tids=ready_tids, ready_mask=ready_mask,
            server_feat=server_feat, cloud_feat=cloud_feat,
            global_feat=global_feat, n_actions=A, free_slots=free_slots,
            cloud_free_slots=cloud_free_slots, candidate_feat=candidate_feat,
            cand_deadline=cand_dl,
            cand_local_press=cand_lp)


def flat_ready_features(obs: GraphObs, max_servers: int) -> np.ndarray:
    R, M = len(obs.ready_idx), obs.server_feat.shape[0]
    srv_block = np.zeros((max_servers, F_SRV), dtype=np.float32)
    srv_block[:min(M, max_servers)] = obs.server_feat[:max_servers]
    srv_flat = srv_block.reshape(-1)
    max_actions = max_servers + 2
    parts = []
    for r in range(R):
        cand = np.zeros((max_actions, F_CAND), dtype=np.float32)
        a = min(obs.candidate_feat.shape[1], max_actions)
        cand[:a] = obs.candidate_feat[r, :a]
        own = obs.node_feat[obs.ready_idx[r]]
        parts.append(np.concatenate([own, srv_flat, obs.cloud_feat,
                                     obs.global_feat, cand.reshape(-1)]))
    if R == 0:
        return np.zeros((0, flat_dim(max_servers)), dtype=np.float32)
    return np.stack(parts, axis=0).astype(np.float32)


def flat_global_vector(obs: GraphObs, max_servers: int) -> np.ndarray:
    M = obs.server_feat.shape[0]
    srv_block = np.zeros((max_servers, F_SRV), dtype=np.float32)
    srv_block[:min(M, max_servers)] = obs.server_feat[:max_servers]
    node_mean = obs.node_feat.mean(axis=0) if obs.node_feat.shape[0] else \
        np.zeros(F_NODE, dtype=np.float32)
    return np.concatenate([node_mean, srv_block.reshape(-1),
                           obs.cloud_feat, obs.global_feat]).astype(np.float32)


def flat_dim(max_servers: int) -> int:
    return (F_NODE + max_servers * F_SRV + F_SRV + F_GLB
            + (max_servers + 2) * F_CAND)


def global_dim(max_servers: int) -> int:
    return F_NODE + max_servers * F_SRV + F_SRV + F_GLB
