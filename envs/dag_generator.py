"""Random layered DAG generator + workflow topology templates (doc 14.1, 20)."""
from typing import Dict, List, Tuple

import numpy as np

from .task_graph import AppDAG, TaskNode, READY, WAITING


def topology_random(rng, n_tasks: int, n_layers: int, density: float,
                    window: int) -> Tuple[List[List[int]], List[Tuple[int, int]]]:
    """Layered random DAG: every non-source gets >=1 predecessor."""
    n_layers = min(n_layers, n_tasks)
    cuts = sorted(rng.choice(np.arange(1, n_tasks), size=n_layers - 1,
                             replace=False)) if n_layers > 1 else []
    sizes = np.diff([0] + list(cuts) + [n_tasks])
    layers, idx = [], 0
    for s in sizes:
        layers.append(list(range(idx, idx + int(s))))
        idx += int(s)
    arcs = []
    for l in range(1, len(layers)):
        for v in layers[l]:
            lo = max(0, l - window)
            cands = [u for ll in range(lo, l) for u in layers[ll]]
            picked = [u for u in cands if rng.random() < density]
            if not picked:
                picked = [cands[int(rng.integers(len(cands)))]]
            arcs += [(u, v) for u in picked]
    return layers, arcs


def topology_chain(rng, n_tasks: int, **kw):
    layers = [[i] for i in range(n_tasks)]
    arcs = [(i, i + 1) for i in range(n_tasks - 1)]
    return layers, arcs


def topology_diamond(rng, n_tasks: int, **kw):
    width = max(2, n_tasks - 2)
    layers = [[0], list(range(1, 1 + width)), [1 + width]]
    arcs = [(0, i) for i in range(1, 1 + width)] + \
           [(i, 1 + width) for i in range(1, 1 + width)]
    return layers, arcs


def topology_fft(rng, n_points_log2: int = 3, **kw):
    p = n_points_log2
    n = 2 ** p
    layers = [list(range(l * n, (l + 1) * n)) for l in range(p + 1)]
    arcs = []
    for l in range(p):
        for j in range(n):
            partner = j ^ (1 << l)
            arcs.append((l * n + j, (l + 1) * n + j))
            arcs.append((l * n + partner, (l + 1) * n + j))
    return layers, arcs


def topology_gauss(rng, m: int = 4, **kw):
    layers, arcs, nid = [], [], 0
    prev_pivot, prev_updates = None, {}
    for k in range(m - 1):
        pivot = nid; nid += 1
        layers.append([pivot])
        if prev_pivot is not None and (k, k) in prev_updates:
            arcs.append((prev_updates[(k, k)], pivot))
        updates = {}
        layer_u = []
        for i in range(k + 1, m):
            for j in range(k + 1, m):
                u = nid; nid += 1
                layer_u.append(u)
                updates[(i, j)] = u
                arcs.append((pivot, u))
                if (i, j) in prev_updates:
                    arcs.append((prev_updates[(i, j)], u))
        if layer_u:
            layers.append(layer_u)
        prev_pivot, prev_updates = pivot, updates
    return layers, arcs


def topology_montage(rng, n_tasks: int, **kw):
    """Simplified Montage (Pegasus) mosaic workflow.

    Parallel input-projection tasks fan into a short sequential aggregation
    pipeline (image table + mosaic add), which fans out to parallel background
    difference tasks.  Structure: wide fan-in -> narrow pipeline -> wide
    fan-out, distinct from the single-wide-layer diamond.
    """
    n_tasks = max(6, int(n_tasks))
    n_src = max(2, n_tasks // 3)
    n_sink = max(2, n_tasks - n_src - 2)
    # Aggregation is a two-step pipeline: the two stages must live on separate
    # layers because same-layer arcs are not allowed (layer-ordered scheduling).
    layers = [
        list(range(n_src)),
        [n_src],
        [n_src + 1],
        list(range(n_src + 2, n_src + 2 + n_sink)),
    ]
    arcs = [(u, n_src) for u in range(n_src)]
    arcs.append((n_src, n_src + 1))
    arcs += [(n_src + 1, v) for v in layers[3]]
    return layers, arcs


def topology_epigenomics(rng, n_tasks: int, **kw):
    """Simplified Epigenomics (Pegasus) genome workflow.

    Independent per-sequence processing chains executed fully in parallel:
    several same-width layers whose arcs only connect consecutive layers of
    the same chain (no cross-chain dependencies).  Stresses many independent
    same-level tasks without any cross-task coordination pressure.
    """
    n_chains = max(2, min(4, int(n_tasks) // 4))
    chain_len = max(2, int(n_tasks) // n_chains)
    n = n_chains * chain_len
    layers = [[c * chain_len + l for c in range(n_chains)]
              for l in range(chain_len)]
    arcs = [(c * chain_len + l, c * chain_len + l + 1)
            for c in range(n_chains) for l in range(chain_len - 1)]
    assert n == max(max(layer) for layer in layers) + 1
    return layers, arcs


TEMPLATES = dict(random=topology_random, chain=topology_chain,
                 diamond=topology_diamond, fft=topology_fft,
                 gauss=topology_gauss, montage=topology_montage,
                 epigenomics=topology_epigenomics)


def build_app(rng: np.random.Generator, app_id: int, id_offset: int,
              env_cfg: dict, dev_cfg: dict, n_edges: int,
              topology: str = "random") -> AppDAG:
    n_tasks = int(rng.integers(env_cfg["tasks_per_app"][0],
                               env_cfg["tasks_per_app"][1] + 1))
    n_layers = int(rng.integers(env_cfg["n_layers"][0],
                                env_cfg["n_layers"][1] + 1))
    if topology == "random":
        layers_loc, arcs_loc = topology_random(
            rng, n_tasks, n_layers,
            env_cfg["edge_density"], env_cfg["layer_window"])
    elif topology == "fft":
        layers_loc, arcs_loc = topology_fft(rng, n_points_log2=2)
    elif topology == "gauss":
        layers_loc, arcs_loc = topology_gauss(rng, m=4)
    else:
        layers_loc, arcs_loc = TEMPLATES[topology](rng, n_tasks)

    local2gid = {}
    nodes: Dict[int, TaskNode] = {}
    levels: Dict[int, List[int]] = {}
    for l, layer in enumerate(layers_loc):
        levels[l] = []
        for u in layer:
            gid = id_offset + len(local2gid)
            local2gid[u] = gid
            c = float(rng.uniform(*env_cfg["cycles_range"]))
            inp = float(rng.uniform(*env_cfg["input_size_range"]))
            out = float(rng.uniform(*env_cfg["edge_data_range"]))
            nodes[gid] = TaskNode(tid=gid, app_id=app_id, level=l, cycles=c,
                                  input_size=inp, output_size=out)
            levels[l].append(gid)

    edges, preds, succs = {}, {g: [] for g in nodes}, {g: [] for g in nodes}
    for (u, v) in arcs_loc:
        gu, gv = local2gid[u], local2gid[v]
        if (gu, gv) in edges:
            continue
        edges[(gu, gv)] = float(rng.uniform(*env_cfg["edge_data_range"]))
        preds[gv].append(gu)
        succs[gu].append(gv)

    app = AppDAG(app_id=app_id, nodes=nodes, edges=edges, preds=preds,
                 succs=succs, levels=levels,
                 nearest_edge=int(rng.integers(n_edges)))

    f_local = dev_cfg["f_local"]
    app.ref_time = app.local_critical_path_time(f_local)
    total_cycles = sum(n.cycles for n in nodes.values())
    app.ref_energy = dev_cfg["e_local_per_gcycle"] * total_cycles
    tight = float(rng.uniform(*env_cfg["deadline_tightness"]))
    app.deadline = tight * app.ref_time
    app.compute_upward_rank(f_avg=f_local, bw_avg=20.0)
    app.validate()

    for s in app.sources():
        nodes[s].status = READY
        nodes[s].ready_time = 0.0
    return app


def generate_app_batch(cfg: dict, rng: np.random.Generator):
    env_cfg, dev_cfg = cfg["env"], cfg["device"]
    apps, offset = [], 0
    mix = env_cfg.get("topology_mix", ["random"])
    for k in range(env_cfg["n_apps"]):
        topo = mix[int(rng.integers(len(mix)))]
        app = build_app(rng, k, offset, env_cfg, dev_cfg,
                        n_edges=env_cfg["n_edges"], topology=topo)
        apps.append(app)
        offset += app.n_tasks
    return apps


# ---- real production DAG structures (Alibaba cluster-trace-v2018) ------------
# Added 2026-12-23, purely additive. One real production DAG per call, drawn
# seed-reproducibly from envs/ali_v2018_library.json (extracted from
# batch_task.csv; dependency decoding per trace_2018.md; instance-clone
# expansion capped at 16 instances/task; 10-20 nodes per job).
# Revert: restore dag_generator.py.bak_20261223 and delete the library file.

_ALI_LIB_CACHE = None


def topology_ali_v2018(rng, n_tasks, **_kw):
    global _ALI_LIB_CACHE
    if _ALI_LIB_CACHE is None:
        import json as _json
        import os as _os
        _p = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)),
                           "ali_v2018_library.json")
        with open(_p, encoding="utf-8") as _f:
            _ALI_LIB_CACHE = _json.load(_f)
    lib = _ALI_LIB_CACHE
    dag = lib[int(rng.integers(0, len(lib)))]
    return [list(l) for l in dag["layers"]], [tuple(a) for a in dag["arcs"]]


TEMPLATES["ali_v2018"] = topology_ali_v2018


# ---- ali_v2018 train/test library subsets (added 2026-12-23, purely additive) ----
# Preregistered held-out split (seed 20261223; 300 train / 80 test jobs, disjoint).
# The two subset files were written by ali_split_library.py. The original
# topology_ali_v2018 above is untouched. Revert: delete this block and the two
# subset files; backups: dag_generator.py.bak_20261223_presplit (pre-split) and
# /root/autodl-tmp/backup_ali_v1_20261223/dag_generator.py (identical).
_ALI_LIB_CACHE_BY_NAME = {}


def _ali_library(fname):
    if fname not in _ALI_LIB_CACHE_BY_NAME:
        import json as _json
        import os as _os
        _p = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), fname)
        with open(_p, encoding="utf-8") as _f:
            _ALI_LIB_CACHE_BY_NAME[fname] = _json.load(_f)
    return _ALI_LIB_CACHE_BY_NAME[fname]


def _make_ali_template(fname):
    def _topology(rng, n_tasks, **_kw):
        lib = _ali_library(fname)
        dag = lib[int(rng.integers(0, len(lib)))]
        return [list(l) for l in dag["layers"]], [tuple(a) for a in dag["arcs"]]
    return _topology


TEMPLATES["ali_v2018_train"] = _make_ali_template("ali_v2018_library_train.json")
TEMPLATES["ali_v2018_test"] = _make_ali_template("ali_v2018_library_test.json")
