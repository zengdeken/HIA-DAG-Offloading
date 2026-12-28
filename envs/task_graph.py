"""Task / DAG data structures (requirements doc sections 6.1-6.3).

Locations are encoded as tuples:
    ("dev", app_id)  -- the user device owning the app
    ("edge", m)      -- edge server m in [0, M)
    ("cloud", 0)     -- the cloud server
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

WAITING, READY, RUNNING, FINISHED = "waiting", "ready", "running", "finished"

Location = Tuple[str, int]


@dataclass
class TaskNode:
    tid: int                  # globally unique id
    app_id: int
    level: int                # topological layer index (0-based)
    cycles: float             # Gcycles
    input_size: float         # MB, device-side input (relevant for sources)
    output_size: float        # MB
    critical_score: float = 0.0   # upward rank (doc 6.2)
    status: str = WAITING
    location: Optional[Location] = None
    ready_time: float = -1.0
    start_time: float = -1.0
    finish_time: float = -1.0
    queue_delay: float = 0.0
    energy: float = 0.0       # user-side energy attributed to this task


@dataclass
class AppDAG:
    app_id: int
    nodes: Dict[int, TaskNode]
    edges: Dict[Tuple[int, int], float]          # (u, v) -> data size MB
    preds: Dict[int, List[int]]
    succs: Dict[int, List[int]]
    levels: Dict[int, List[int]]                 # level -> [tid]
    deadline: float = 0.0
    ref_time: float = 0.0     # local critical-path time, normalization ref
    ref_energy: float = 0.0   # all-local energy, normalization ref
    arrival_time: float = 0.0
    finish_time: float = -1.0
    nearest_edge: int = 0     # used by the Nearest-edge rule baseline

    @property
    def n_tasks(self) -> int:
        return len(self.nodes)

    @property
    def n_layers(self) -> int:
        return len(self.levels)

    def sources(self) -> List[int]:
        return [t for t in self.nodes if len(self.preds[t]) == 0]

    def sinks(self) -> List[int]:
        return [t for t in self.nodes if len(self.succs[t]) == 0]

    def is_done(self) -> bool:
        return all(n.status == FINISHED for n in self.nodes.values())

    def compute_upward_rank(self, f_avg: float, bw_avg: float) -> None:
        """critical_score(i) = w_i + max_{j in succ(i)} (c_ij + score(j)),
        with w_i = cycles_i / f_avg and c_ij = data_ij / bw_avg (HEFT-style)."""
        order = sorted(self.nodes, key=lambda t: -self.nodes[t].level)
        for t in order:
            node = self.nodes[t]
            w = node.cycles / f_avg
            best = 0.0
            for j in self.succs[t]:
                c = self.edges[(t, j)] / bw_avg
                best = max(best, c + self.nodes[j].critical_score)
            node.critical_score = w + best

    def local_critical_path_time(self, f_local: float) -> float:
        """Critical-path length under all-local execution, zero comm."""
        memo: Dict[int, float] = {}
        order = sorted(self.nodes, key=lambda t: -self.nodes[t].level)
        for t in order:
            w = self.nodes[t].cycles / f_local
            memo[t] = w + max((memo[j] for j in self.succs[t]), default=0.0)
        return max((memo[s] for s in self.sources()), default=0.0)

    def validate(self) -> None:
        """Structural invariants: acyclic by layering; non-sources have preds."""
        for (u, v) in self.edges:
            assert self.nodes[u].level < self.nodes[v].level, \
                f"arc ({u},{v}) does not go forward in layers"
        for t, node in self.nodes.items():
            if node.level > 0:
                assert len(self.preds[t]) > 0, f"non-source task {t} has no predecessor"
