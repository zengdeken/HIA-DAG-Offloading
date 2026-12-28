from envs.dag_generator import build_app, generate_app_batch
from utils.config_loader import load_config
from utils.seed import make_rng

CFG = load_config("configs/default.yaml")


def test_layered_random_dag_is_acyclic_and_connected():
    rng = make_rng(1)
    for _ in range(20):
        app = build_app(rng, 0, 0, CFG["env"], CFG["device"], 3, "random")
        app.validate()
        assert app.n_tasks == sum(len(v) for v in app.levels.values())
        assert len(app.sources()) >= 1 and len(app.sinks()) >= 1


def test_templates_build():
    rng = make_rng(2)
    for name in ["chain", "diamond", "fft", "gauss"]:
        app = build_app(rng, 0, 0, CFG["env"], CFG["device"], 3, name)
        app.validate()
        assert app.ref_time > 0 and app.deadline > app.ref_time * 0.99


def test_batch_global_ids_unique():
    rng = make_rng(3)
    apps = generate_app_batch(CFG, rng)
    ids = [t for a in apps for t in a.nodes]
    assert len(ids) == len(set(ids))


def test_upward_rank_monotone_along_paths():
    rng = make_rng(4)
    app = build_app(rng, 0, 0, CFG["env"], CFG["device"], 3, "random")
    for (u, v) in app.edges:
        assert app.nodes[u].critical_score > app.nodes[v].critical_score
