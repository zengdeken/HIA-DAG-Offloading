import copy
import os
import yaml


def _deep_update(base: dict, upd: dict) -> dict:
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path: str) -> dict:
    """Load a YAML config; supports `inherit: <file>` resolved relative to
    the config's own directory (recursively)."""
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    parent = cfg.pop("inherit", None)
    if parent:
        base = load_config(os.path.join(os.path.dirname(path), parent))
        cfg = _deep_update(copy.deepcopy(base), cfg)
    return cfg
