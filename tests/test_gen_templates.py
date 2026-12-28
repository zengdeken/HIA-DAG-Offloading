"""Generalization templates: montage / epigenomics structural validity."""
import numpy as np
import pytest

from envs.dag_generator import TEMPLATES, topology_montage, topology_epigenomics


def _check_dag(layers, arcs, name):
    n_nodes = sum(len(l) for l in layers)
    ids = [u for l in layers for u in l]
    assert sorted(ids) == list(range(n_nodes)), f"{name}: ids not a permutation"
    for (u, v) in arcs:
        assert 0 <= u < n_nodes and 0 <= v < n_nodes, f"{name}: arc out of range"
        lu = next(i for i, l in enumerate(layers) if u in l)
        lv = next(i for i, l in enumerate(layers) if v in l)
        assert lu < lv, f"{name}: arc goes backwards ({u} L{lu} -> {v} L{lv})"
    preds = {u: 0 for l in layers for u in l}
    succs = {u: 0 for l in layers for u in l}
    for (u, v) in arcs:
        preds[v] += 1
        succs[u] += 1
    # exactly one source layer and one sink layer with no orphans inside
    for l_i, l in enumerate(layers):
        for u in l:
            if l_i == 0:
                assert preds[u] == 0
            else:
                assert preds[u] >= 1, f"{name}: orphan {u} in layer {l_i}"
            if l_i == len(layers) - 1:
                assert succs[u] == 0
            else:
                assert succs[u] >= 1, f"{name}: dead-end {u} in layer {l_i}"


@pytest.mark.parametrize("n_tasks", [12, 13, 16])
def test_montage_structure(n_tasks):
    rng = np.random.default_rng(0)
    layers, arcs = topology_montage(rng, n_tasks)
    _check_dag(layers, arcs, "montage")
    assert len(layers[0]) >= 2 and len(layers[-1]) >= 2


@pytest.mark.parametrize("n_tasks", [12, 13, 16])
def test_epigenomics_structure(n_tasks):
    rng = np.random.default_rng(0)
    layers, arcs = topology_epigenomics(rng, n_tasks)
    _check_dag(layers, arcs, "epigenomics")
    # chain arcs connect consecutive layers within one chain (id diff = +1)
    for (u, v) in arcs:
        assert v - u == 1


def test_registered_in_templates():
    for name in ("montage", "epigenomics"):
        assert name in TEMPLATES


def test_build_app_end_to_end(tmp_path):
    """Full pipeline: build_app must validate() for every template."""
    from utils.config_loader import load_config
    from envs.dag_generator import build_app

    cfg = load_config("configs/conflict_stress_cost_stable.yaml")
    rng = np.random.default_rng(3)
    for topo in ("diamond", "fft", "gauss", "montage", "epigenomics", "chain"):
        app = build_app(rng, 0, 0, cfg["env"], cfg["device"],
                        n_edges=cfg["env"]["n_edges"], topology=topo)
        app.validate()
        assert app.n_tasks >= 2
