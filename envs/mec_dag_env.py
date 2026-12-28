"""SMDP multi-app DAG offloading environment.

Action encoding: 0 = local, 1..M = edge_m, M+1 = cloud.

This revision removes three common degeneracies:
1. cloud has finite parallelism/queueing (server_model.CloudServer);
2. queue limits are physical constraints for *all* policies, not only IA;
3. the environment exposes action-conditional latency/energy estimates used by
   the pointer policy, including predecessor-data location.
"""
import heapq
from typing import Dict, List, Optional, Tuple

import numpy as np

from .dag_generator import generate_app_batch
from .delay_energy_model import (device_tx_energy, exec_time,
                                 local_compute_energy, transfer_time)
from .reward_model import app_cost_and_reward, team_training_reward
from .server_model import ServerPool
from .task_graph import FINISHED, READY, RUNNING, WAITING
from utils.metrics import EpisodeMetrics
from utils.seed import make_rng

LOCAL = 0


class MecDagEnv:
    def __init__(self, cfg: dict, seed: Optional[int] = None):
        self.cfg = cfg
        self.M = cfg["env"]["n_edges"]
        self.n_actions = self.M + 2
        self.CLOUD = self.M + 1
        self.seed = cfg["seed"] if seed is None else seed
        self.rng = make_rng(self.seed)
        self._episode_count = 0

    def reset(self, apps=None) -> dict:
        rng = make_rng(self.seed + 10_000 * self._episode_count)
        self._episode_count += 1
        self.apps = apps if apps is not None else generate_app_batch(self.cfg, rng)
        self.tasks = {t.tid: t for a in self.apps for t in a.nodes.values()}
        self.app_of = {t.tid: a for a in self.apps for t in a.nodes.values()}
        self.pool = ServerPool(self.cfg, n_apps=len(self.apps), rng=rng)
        self.t = 0.0
        self._event_heap: List[Tuple[float, int, int]] = []
        self._seq = 0
        self._app_energy = {a.app_id: 0.0 for a in self.apps}
        self._app_cloud_tasks = {a.app_id: 0 for a in self.apps}
        self.metrics = EpisodeMetrics()
        self.done = False
        return self._obs()

    def get_ready_tasks(self) -> List[int]:
        return [tid for tid, n in self.tasks.items() if n.status == READY]

    def action_mask(self, tid: int) -> np.ndarray:
        """Physical feasibility mask at the beginning of the decision epoch.

        Simultaneous requests can still exceed the remaining capacity; ``step``
        applies a neutral deterministic safety repair to the whole joint action.
        Local is always feasible, so the mask can never be all false.
        """
        mask = np.ones(self.n_actions, dtype=bool)
        for m, cap in enumerate(self.capacities()):
            if cap <= 0:
                mask[m + 1] = False
        if self.pool.cloud_capacity(self.t) <= 0:
            mask[self.CLOUD] = False
        mask[LOCAL] = True
        return mask

    def capacities(self) -> List[int]:
        return self.pool.capacities(self.t)

    def get_global_state(self) -> dict:
        return dict(
            time=self.t,
            server_features=self.pool.features(self.t),
            cloud_queue=self.pool.cloud.queue_len(self.t),
            cloud_utilization=self.pool.cloud.utilization(self.t),
            n_finished=sum(n.status == FINISHED for n in self.tasks.values()),
            n_total=len(self.tasks),
            ready=self.get_ready_tasks(),
        )

    # ------------------------------------------------------------------
    def step(self, actions: Dict[int, int]):
        assert not self.done, "episode finished; call reset()"
        ready = set(self.get_ready_tasks())
        assert set(actions) == ready, \
            f"joint action must cover the ready set exactly (got {set(actions)} vs {ready})"
        for tid, act in actions.items():
            assert 0 <= int(act) < self.n_actions, f"invalid action {act} for task {tid}"

        intended = {int(t): int(a) for t, a in actions.items()}
        executed, projected = self._project_to_capacity(intended)

        t_n = self.t
        share_per_edge: Dict[int, int] = {}
        for _, a in executed.items():
            if 1 <= a <= self.M:
                share_per_edge[a - 1] = share_per_edge.get(a - 1, 0) + 1

        for tid, a in sorted(executed.items()):
            self._schedule(tid, a, share_per_edge)

        reward, finish_events = self._advance()
        delta = self.t - t_n
        info = dict(finish_events=finish_events, time=self.t, delta=delta,
                    capacities=self.capacities(),
                    intended_actions=intended, executed_actions=executed,
                    projected_count=projected)
        if self.done:
            self.metrics.makespan = self.t
            loads = self.pool.normalized_resource_loads(self.t)
            info["episode_metrics"] = self.metrics.summary(
                self.pool.edge_busy_times(), loads)
        return self._obs(), reward, delta, self.done, info

    def _project_to_capacity(self, actions: Dict[int, int]):
        """Neutral physical safety repair for simultaneous over-capacity actions.

        This layer must *not* solve the coordination problem for the learner.
        For each shared resource it keeps a deterministic task-id prefix and
        sends overflow to local execution, which is always feasible.  It uses no
        critical-path priority, learned score, queue-cost estimate or reward
        weight.  A proper IA coordinator should therefore arrive here already
        feasible and incur ``projected_count == 0``.
        """
        out = dict(actions)
        rejected = []

        edge_caps = list(self.capacities())
        for m, cap in enumerate(edge_caps):
            req = sorted(tid for tid, a in out.items() if a == m + 1)
            rejected.extend(req[max(0, int(cap)):])

        cloud_cap = max(0, int(self.pool.cloud_capacity(self.t)))
        req_cloud = sorted(tid for tid, a in out.items() if a == self.CLOUD)
        rejected.extend(req_cloud[cloud_cap:])

        # Local is the deliberately neutral terminal repair.  The environment
        # never evaluates candidate costs to choose an alternative server.
        for tid in sorted(set(rejected)):
            out[tid] = LOCAL
        return out, len(set(rejected))

    # ------------------------------------------------------------------
    def _loc_of_action(self, tid: int, a: int):
        if a == LOCAL:
            return ("dev", self.tasks[tid].app_id)
        if a == self.CLOUD:
            return ("cloud", 0)
        return ("edge", a - 1)

    def _communication_components(self, tid: int, loc, share_per_edge=None):
        node, app = self.tasks[tid], self.app_of[tid]
        dev_loc = ("dev", app.app_id)
        comps, dev_upload, total_data, same_data = [], 0.0, 0.0, 0.0
        if not app.preds[tid]:
            data = float(node.input_size)
            tt = transfer_time(data, dev_loc, loc, self.pool, share_per_edge)
            comps.append(tt)
            total_data += data
            same_data += data if dev_loc == loc else 0.0
            if loc != dev_loc:
                dev_upload += tt
        for j in app.preds[tid]:
            src = self.tasks[j].location
            data = float(app.edges[(j, tid)])
            tt = transfer_time(data, src, loc, self.pool, share_per_edge)
            comps.append(tt)
            total_data += data
            same_data += data if src == loc else 0.0
            if src == dev_loc and loc != dev_loc:
                dev_upload += tt
        comm = max(comps) if comps else 0.0
        same_ratio = same_data / max(total_data, 1e-9)
        return comm, dev_upload, same_ratio

    def estimate_action(self, tid: int, a: int) -> dict:
        """Estimate action-conditional cost from the current state.

        Used only as an observation feature/fallback score; actual scheduling is
        still performed by the event simulator.
        """
        node, app = self.tasks[tid], self.app_of[tid]
        loc = self._loc_of_action(tid, int(a))
        comm, dev_upload, same_ratio = self._communication_components(tid, loc)
        arrival = self.t + comm
        if loc[0] == "dev":
            res = self.pool.devices[app.app_id]
            occupancy = res.queue_len(self.t) / max(len(app.nodes), 1)
        elif loc[0] == "edge":
            res = self.pool.edges[loc[1]]
            occupancy = res.queue_len(self.t) / max(self.pool.queue_limit, 1)
        else:
            res = self.pool.cloud
            occupancy = res.queue_len(self.t) / max(res.queue_limit, 1)
        exe = exec_time(node.cycles, res.f)
        wait = res.estimated_wait(arrival)
        energy = device_tx_energy(dev_upload, self.cfg["device"])
        if loc[0] == "dev":
            energy += local_compute_energy(node.cycles, self.cfg["device"])
        return dict(comm_time=float(comm), queue_wait=float(wait),
                    exec_time=float(exe), total_time=float(comm + wait + exe),
                    energy=float(energy), same_data_ratio=float(same_ratio),
                    occupancy=float(np.clip(occupancy, 0.0, 2.0)))

    def _schedule(self, tid: int, a: int, share_per_edge):
        node, app = self.tasks[tid], self.app_of[tid]
        loc = self._loc_of_action(tid, a)
        comm, dev_upload, _ = self._communication_components(
            tid, loc, share_per_edge)
        arrival = self.t + comm

        if loc[0] == "dev":
            res = self.pool.devices[app.app_id]
        elif loc[0] == "edge":
            res = self.pool.edges[loc[1]]
        else:
            res = self.pool.cloud
            self._app_cloud_tasks[app.app_id] += 1
        start, finish = res.schedule(arrival, exec_time(node.cycles, res.f))

        e = device_tx_energy(dev_upload, self.cfg["device"])
        if loc[0] == "dev":
            e += local_compute_energy(node.cycles, self.cfg["device"])
        node.energy = e
        self._app_energy[app.app_id] += e

        node.status = RUNNING
        node.location = loc
        node.start_time, node.finish_time = start, finish
        node.queue_delay = start - arrival
        heapq.heappush(self._event_heap, (finish, self._seq, tid))
        self._seq += 1

    def _advance(self):
        reward, finish_events = 0.0, []
        while self._event_heap:
            f_time, _, tid = heapq.heappop(self._event_heap)
            self.t = f_time
            finish_events.append(tid)
            reward += self._mark_finished(tid)
            while self._event_heap and self._event_heap[0][0] <= self.t + 1e-12:
                _, _, tid2 = heapq.heappop(self._event_heap)
                finish_events.append(tid2)
                reward += self._mark_finished(tid2)
            if self.get_ready_tasks():
                return reward, finish_events
        self.done = True
        return reward, finish_events

    def _mark_finished(self, tid: int) -> float:
        node, app = self.tasks[tid], self.app_of[tid]
        node.status = FINISHED
        for j in app.succs[tid]:
            if self.tasks[j].status == WAITING and all(
                    self.tasks[p].status == FINISHED for p in app.preds[j]):
                self.tasks[j].status = READY
                self.tasks[j].ready_time = self.t
        if app.is_done() and app.finish_time < 0:
            app.finish_time = self.t
            cloud_ratio = self._app_cloud_tasks[app.app_id] / max(app.n_tasks, 1)
            loads = self.pool.normalized_resource_loads(self.t)
            C, R, (T_k, *_), = app_cost_and_reward(
                app, self._app_energy[app.app_id], loads,
                self.cfg["reward"], cloud_usage_ratio=cloud_ratio)
            self.metrics.add_app(app.app_id, T_k,
                                 self._app_energy[app.app_id], C, R,
                                 violated=T_k > app.deadline,
                                 deadline=app.deadline,
                                 cloud_usage_ratio=cloud_ratio)
            return team_training_reward(C, R, len(self.apps), self.cfg["reward"])
        return 0.0

    def _obs(self) -> dict:
        return self.get_global_state()
