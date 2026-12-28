"""Edge / cloud / device resource models.

Revision highlights
-------------------
* Edge/device resources remain FCFS single-server queues.
* Cloud is no longer an infinite-parallel, zero-queue resource.  It is a
  configurable multi-slot FCFS resource, which removes the degenerate
  ``cloud_only`` optimum caused by the previous model.
* All resources expose queue, waiting-time and utilisation estimates so the
  featurizer can build action-conditional cost features.
"""
from typing import List

import numpy as np


class _FcfsResource:
    def __init__(self, f: float):
        self.f = float(f)                 # GHz
        self.available_time = 0.0
        self.busy_time = 0.0
        self._pending: List[float] = []

    def queue_len(self, now: float) -> int:
        self._pending = [t for t in self._pending if t > now + 1e-12]
        return len(self._pending)

    def estimated_start(self, arrival: float) -> float:
        return max(float(arrival), self.available_time)

    def estimated_wait(self, arrival: float) -> float:
        return max(0.0, self.estimated_start(arrival) - float(arrival))

    def schedule(self, arrival: float, exec_time: float):
        start = self.estimated_start(arrival)
        finish = start + float(exec_time)
        self.available_time = finish
        self.busy_time += float(exec_time)
        self._pending.append(finish)
        return start, finish

    def utilization(self, now: float) -> float:
        return float(np.clip(self.busy_time / max(float(now), 1e-9), 0.0, 1.0))


class Device(_FcfsResource):
    def __init__(self, app_id: int, f_local: float):
        super().__init__(f_local)
        self.app_id = app_id


class EdgeServer(_FcfsResource):
    def __init__(self, sid: int, f: float, bandwidth: float):
        super().__init__(f)
        self.sid = sid
        self.bandwidth = float(bandwidth)


class CloudServer:
    """Finite-parallel cloud resource with a shared FCFS waiting queue.

    The earliest available execution slot accepts the next job.  ``queue_len``
    counts all unfinished cloud jobs, so a configurable admission limit can be
    applied consistently with edge servers.
    """

    def __init__(self, f: float, wan_bw: float, backhaul: float,
                 parallelism: int = 4, queue_limit: int = 12):
        self.f = float(f)
        self.wan_bw = float(wan_bw)
        self.backhaul = float(backhaul)
        self.parallelism = max(1, int(parallelism))
        self.queue_limit = max(self.parallelism, int(queue_limit))
        self.busy_time = 0.0
        self._slot_available = np.zeros(self.parallelism, dtype=np.float64)
        self._pending: List[float] = []

    @property
    def available_time(self) -> float:
        return float(self._slot_available.min())

    def queue_len(self, now: float) -> int:
        self._pending = [t for t in self._pending if t > now + 1e-12]
        return len(self._pending)

    def capacity(self, now: float) -> int:
        return max(0, self.queue_limit - self.queue_len(now))

    def estimated_start(self, arrival: float) -> float:
        return max(float(arrival), float(self._slot_available.min()))

    def estimated_wait(self, arrival: float) -> float:
        return max(0.0, self.estimated_start(arrival) - float(arrival))

    def schedule(self, arrival: float, exec_time: float):
        slot = int(np.argmin(self._slot_available))
        start = max(float(arrival), float(self._slot_available[slot]))
        finish = start + float(exec_time)
        self._slot_available[slot] = finish
        self.busy_time += float(exec_time)
        self._pending.append(finish)
        return start, finish

    def utilization(self, now: float) -> float:
        denom = self.parallelism * max(float(now), 1e-9)
        return float(np.clip(self.busy_time / denom, 0.0, 1.0))


class ServerPool:
    def __init__(self, cfg: dict, n_apps: int, rng: np.random.Generator):
        s = cfg["servers"]
        self.edges: List[EdgeServer] = []
        for m in range(cfg["env"]["n_edges"]):
            f = float(rng.uniform(*s["f_edge_range"]))
            bw = float(rng.uniform(*s["bw_edge_range"]))
            self.edges.append(EdgeServer(m, f, bw))
        c = s["cloud"]
        self.cloud = CloudServer(
            c["f_cloud"], c["wan_bw"], c["backhaul_latency"],
            parallelism=c.get("parallelism", 4),
            queue_limit=c.get("queue_limit", max(8, 2 * c.get("parallelism", 4))),
        )
        self.devices = [Device(k, cfg["device"]["f_local"])
                        for k in range(n_apps)]
        self.inter_edge_bw = float(s["inter_edge_bw"])
        self.queue_limit = int(s["queue_limit"])

    def capacities(self, now: float) -> List[int]:
        return [max(0, self.queue_limit - e.queue_len(now)) for e in self.edges]

    def cloud_capacity(self, now: float) -> int:
        return self.cloud.capacity(now)

    def edge_busy_times(self) -> List[float]:
        return [e.busy_time for e in self.edges]

    def normalized_resource_loads(self, now: float) -> List[float]:
        """Capacity-normalised edge + cloud loads used by the reward model."""
        return [e.utilization(now) for e in self.edges] + [self.cloud.utilization(now)]

    def features(self, now: float) -> np.ndarray:
        """Raw per-edge-server features [M, 4]:
        (cpu, queue_len, bandwidth, utilization).
        """
        rows = [[e.f, e.queue_len(now), e.bandwidth, e.utilization(now)]
                for e in self.edges]
        return np.asarray(rows, dtype=np.float32)
