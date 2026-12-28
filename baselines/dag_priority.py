"""Static DAG-analysis helpers shared by the additional scheduling baselines.

Everything here is derived from immutable per-episode DAG structure (cycles,
edge data sizes, topological levels) plus the server pool's frequency and
bandwidth parameters.  Results are cached on the ``AppDAG`` object itself, so
they are recomputed once per episode and never leak across episodes.

The communication model deliberately reuses ``envs.delay_energy_model
.transfer_time`` rather than re-deriving bandwidth arithmetic, so that the
heuristics see exactly the same comm costs as the simulator.
"""
from __future__ import annotations

from typing import List, Set, Tuple

import numpy as np

from envs.delay_energy_model import transfer_time

Location = Tuple[str, int]


def action_location(action: int, app_id: int, M: int) -> Location:
    """Map the benchmark's fixed action encoding to a physical location."""
    if action == 0:
        return ("dev", app_id)
    if action == M + 1:
        return ("cloud", 0)
    return ("edge", action - 1)


def processor_frequencies(env, app) -> List[float]:
    """Per-action compute rate in GHz, ordered [local, edge_0..edge_{M-1}, cloud]."""
    freqs = [float(env.cfg["device"]["f_local"])]
    freqs += [float(edge.f) for edge in env.pool.edges]
    freqs.append(float(env.pool.cloud.f))
    return freqs


def optimistic_cost_table(env, app) -> np.ndarray:
    """OCT[i, a]: optimistic remaining time when task i runs on processor a.

    Standard PEFT definition (Arabnejad & Barbosa, TPDS 2014) evaluated with
    the simulator's own transfer costs::

        OCT(i, a) = max_{j in succ(i)} min_b [ comm(i,a -> j,b) + w(j,b) + OCT(j,b) ]

    computed in reverse topological order, with ``OCT(i, a) = 0`` for sinks.
    """
    cached = getattr(app, "_oct_cache", None)
    if cached is not None:
        return cached

    tids = sorted(app.nodes)
    index = {tid: k for k, tid in enumerate(tids)}
    freqs = processor_frequencies(env, app)
    n_proc = len(freqs)
    M = env.M

    work = np.empty((len(tids), n_proc), dtype=np.float64)
    for tid in tids:
        cycles = float(app.nodes[tid].cycles)
        for a in range(n_proc):
            work[index[tid], a] = cycles / max(freqs[a], 1e-9)

    table = np.zeros((len(tids), n_proc), dtype=np.float64)
    locations = [action_location(a, app.app_id, M) for a in range(n_proc)]

    for tid in sorted(tids, key=lambda t: -app.nodes[t].level):
        succs = app.succs[tid]
        if not succs:
            continue
        for a in range(n_proc):
            best_over_succ = 0.0
            for j in succs:
                data = float(app.edges[(tid, j)])
                best_over_proc = float("inf")
                for b in range(n_proc):
                    comm = transfer_time(data, locations[a], locations[b], env.pool)
                    cand = comm + work[index[j], b] + table[index[j], b]
                    if cand < best_over_proc:
                        best_over_proc = cand
                if best_over_proc > best_over_succ:
                    best_over_succ = best_over_proc
            table[index[tid], a] = best_over_succ

    app._oct_cache = table
    app._oct_index = index
    return table


def oct_priority(env, app) -> dict:
    """PEFT task priority: optimistic remaining path length including the task.

    ``rank_oct(i) = max_a [ w(i,a) + OCT(i,a) ]`` -- the best-case remaining
    execution time of the path starting at ``i``.  Including ``w(i)`` makes this
    the remaining *path length* rather than only its tail, which keeps the
    ordering comparable across DAG levels.
    """
    table = optimistic_cost_table(env, app)
    index = app._oct_index
    freqs = processor_frequencies(env, app)
    out = {}
    for tid in app.nodes:
        self_time = np.asarray(
            [float(app.nodes[tid].cycles) / max(f, 1e-9) for f in freqs])
        out[tid] = float((self_time + table[index[tid]]).max())
    return out


def critical_path_tasks(env, app) -> Set[int]:
    """Critical path under the DAG's own upward rank, as a task id set."""
    cached = getattr(app, "_cp_cache", None)
    if cached is not None:
        return cached

    sources = app.sources()
    if not sources:
        app._cp_cache = set()
        return app._cp_cache
    current = max(sources, key=lambda t: app.nodes[t].critical_score)
    path = [current]
    while app.succs[current]:
        current = max(
            app.succs[current],
            key=lambda j: float(app.edges[(current, j)]) + app.nodes[j].critical_score,
        )
        path.append(current)
    app._cp_cache = set(path)
    return app._cp_cache


def critical_path_processor(env, app) -> int:
    """Processor that minimises critical-path length if the path ran there.

    CPOP assigns the whole critical path to one processor; here that processor
    is the action minimising the path's summed execution time plus per-task
    transfer overhead (the cloud therefore pays its backhaul once per task).
    """
    cached = getattr(app, "_cp_proc_cache", -1)
    if cached >= 0:
        return cached

    cp = critical_path_tasks(env, app)
    freqs = processor_frequencies(env, app)
    M = env.M
    cycles = float(sum(app.nodes[t].cycles for t in cp))

    best_a, best_cost = 0, float("inf")
    for a in range(len(freqs)):
        cost = cycles / max(freqs[a], 1e-9)
        if a == M + 1:
            # Cloud pays the WAN backhaul on every task that leaves the device.
            cost += len(cp) * env.pool.cloud.backhaul
        if cost < best_cost:
            best_cost, best_a = cost, a
    app._cp_proc_cache = best_a
    return best_a
