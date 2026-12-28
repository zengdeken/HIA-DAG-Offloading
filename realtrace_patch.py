"""Trace-driven parameters for the MEC env (patch v2).

Applied only when ``cfg["env"]["param_source"] == "realtrace"``.  The synthetic
path is never touched, so all historical checkpoints reproduce unchanged.

What is replaced, and how
  1. task compute demand  -- bootstrap MR-Leo instruction counts, rescaled so
     the median task needs ``realtrace_p50_gcycle`` on a 1 GHz node.
  2. task input volume    -- measured MR-Leo uplink frame size (41 kB).
  3. access bandwidth     -- measured LTE downlink trace, replayed per decision
     epoch on the device->edge path (p50 5.4 Mbps, 10.5% outage seconds).
  4. WAN bandwidth        -- measured LTE uplink trace for anything touching
     the cloud (p50 107 kbps), so "send it to the cloud" carries the real
     wide-area cost.
  5. node heterogeneity   -- measured Jetson Nano / RPi 4 speed ratios, mapped
     onto the edge servers (slowest nodes), device stays the reference.

Unit convention
  The simulator expresses bandwidth in MB/s, not Mbps (``bw_edge_range`` is
  [10, 30] against tasks of 0.5-4 MB).  Measured traces are in kbps, so the
  conversion is ``MB/s = kbps / 8000``.  Getting this wrong by the usual 8x
  would silently make the trace-driven arm strictly harsher.

Not replaced (documented honestly in the paper)
  * DAG topology -- MR-Leo is a 15-stream video pipeline with no DAG
    structure, so topology stays synthetic / standard-workflow.
  * Arrival process -- the generator instantiates all applications at t=0, so
    there is no inter-arrival process to drive.  We therefore make no claim
    about measured arrival burstiness.
"""
from __future__ import annotations

import os
from typing import Dict, Optional

import numpy as np

# outage seconds are replayed as a tiny-but-positive bandwidth so that
# transfer_time stays finite; 41 kB at 0.02 MB/s is ~2 s, i.e. effectively
# unreachable within a deadline, without dividing by zero.
_OUTAGE_MBPS = 0.02

_STATE: Dict[str, object] = {"provider": None, "applied": False}


class RealTraceParams:
    """Serves measured parameters to the simulator."""

    def __init__(self, npz_path: str, target_p50_gcycle: float = 0.30,
                 seed: int = 0):
        if not os.path.exists(npz_path):
            raise FileNotFoundError(
                "real-trace params not found: %s. Upload "
                "realtrace_data/params.npz to realtrace_cache/." % npz_path)
        d = np.load(npz_path, allow_pickle=False)
        self._d = d
        self.rng = np.random.default_rng(seed)

        mi = np.asarray(d["mi_instructions"], dtype=np.float64)
        self._mi = mi
        self._mi_p50 = float(np.percentile(mi, 50))
        self._cyc_scale = target_p50_gcycle * 1e9 / (self._mi_p50 * 1e6)

        self._up_bytes = np.asarray(d["uplink_bytes"], dtype=np.float64)

        dl = np.asarray(d["lte_dl_kbps"], dtype=np.float64)
        ul = np.asarray(d["lte_ul_kbps"], dtype=np.float64)
        # shuffle once: the original ordering is a drive route, not something
        # we want the agent to memorise across episodes
        self._dl_seq = dl[self.rng.permutation(len(dl))]
        self._ul_seq = ul[self.rng.permutation(len(ul))]
        self._t = int(self.rng.integers(0, max(len(self._dl_seq) - 1, 1)))

        self.rel_jetson = float(d["rel_compute_jetson"])
        self.rel_rpi4 = float(d["rel_compute_rpi4"])

    # -- sampling ---------------------------------------------------------
    def sample_cycles_gcycle(self, n: int) -> np.ndarray:
        idx = self.rng.integers(0, len(self._mi), size=n)
        return self._mi[idx] * 1e6 * self._cyc_scale / 1e9

    def sample_input_mb(self, n: int) -> np.ndarray:
        idx = self.rng.integers(0, len(self._up_bytes), size=n)
        return self._up_bytes[idx] / 1e6

    # -- bandwidth in the simulator's MB/s convention ---------------------
    def access_mbps(self) -> float:
        kbps = float(self._dl_seq[self._t % len(self._dl_seq)])
        if kbps <= 0:
            return _OUTAGE_MBPS
        return kbps / 8000.0

    def wan_mbps(self) -> float:
        kbps = float(self._ul_seq[self._t % len(self._ul_seq)])
        if kbps <= 0:
            return _OUTAGE_MBPS
        return kbps / 8000.0

    def advance(self, seconds: float = 1.0) -> None:
        self._t += max(1, int(round(float(seconds))))

    def node_speed_ghz(self, n_edges: int,
                       device_ghz: float = 1.0) -> tuple:
        """Absolute compute capacities derived from the measured ratios.

        The measured set is {D01 x86, Jetson Nano, RPi 4}, where D01 is the
        fastest and the ratios are *slowness* factors relative to it:
        Jetson = D01 / 5.25, RPi 4 = D01 / 6.28.

        Mapping onto the MEC layout (measured magnitudes, not a free choice):
          device        = RPi 4 class                -> device_ghz
          edge server 0 = x86 (D01) class            -> device_ghz * 6.28
          edge server 1 = Jetson Nano class          -> device_ghz * 6.28/5.25
          edge server 2 = RPi 4 class                -> device_ghz
        i.e. everything is expressed through the two measured ratios, so the
        *relative* speeds are exactly the measured ones.
        """
        x86 = device_ghz * self.rel_rpi4          # D01 relative to RPi 4
        jetson = x86 / self.rel_jetson            # Jetson relative to D01
        rpi = device_ghz
        ladder = [x86, jetson, rpi]
        speeds = [ladder[i % len(ladder)] for i in range(n_edges)]
        return speeds, device_ghz

    def summary(self) -> Dict[str, float]:
        return dict(
            mi_p50=self._mi_p50,
            cyc_scale=float(self._cyc_scale),
            up_bytes=float(np.median(self._up_bytes)),
            dl_p50_MBps=float(np.percentile(self._dl_seq, 50)) / 8000.0,
            dl_outage=float((self._dl_seq <= 0).mean()),
            ul_p50_MBps=float(np.percentile(self._ul_seq, 50)) / 8000.0,
            rel_jetson=self.rel_jetson,
            rel_rpi4=self.rel_rpi4,
        )


# ---------------------------------------------------------------------------
def _install(cfg: dict) -> Optional[RealTraceParams]:
    env_cfg = cfg.get("env", {})
    npz = env_cfg.get(
        "realtrace_npz",
        os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "realtrace_cache", "params.npz"),
    )
    prov = RealTraceParams(
        npz,
        target_p50_gcycle=float(env_cfg.get("realtrace_p50_gcycle", 0.30)),
        seed=int(cfg.get("seed", 0)),
    )

    from envs import dag_generator as dg
    from envs import mec_dag_env as mde

    # ---- 1. task compute + input size ---------------------------------
    orig_build = dg.build_app

    def build_app(rng, app_id, id_offset, env_cfg_, dev_cfg, n_edges,
                  topology="random"):
        app = orig_build(rng, app_id, id_offset, env_cfg_, dev_cfg,
                         n_edges, topology)
        tids = sorted(app.nodes)
        cyc = prov.sample_cycles_gcycle(len(tids))
        inp = prov.sample_input_mb(len(tids))
        for j, tid in enumerate(tids):
            app.nodes[tid].cycles = float(cyc[j])
            app.nodes[tid].input_size = float(inp[j])
        app.ref_time = app.local_critical_path_time(dev_cfg["f_local"])
        total = sum(nd.cycles for nd in app.nodes.values())
        app.ref_energy = dev_cfg["e_local_per_gcycle"] * total
        tight = float(rng.uniform(*env_cfg_["deadline_tightness"]))
        app.deadline = tight * app.ref_time
        app.compute_upward_rank(f_avg=dev_cfg["f_local"], bw_avg=20.0)
        app.validate()
        return app

    dg.build_app = build_app
    mde.generate_app_batch = dg.generate_app_batch

    # ---- 2. node speeds + per-epoch bandwidth --------------------------
    orig_reset = mde.MecDagEnv.reset

    def reset(self, apps=None):
        out = orig_reset(self, apps)
        _refresh_links(self)
        return out

    orig_step = mde.MecDagEnv.step

    def step(self, actions):
        prov.advance(1.0)
        _refresh_links(self)
        return orig_step(self, actions)

    def _refresh_links(env):
        # absolute capacities from measured ratios; f_local is the device speed
        speeds, dev_ghz = prov.node_speed_ghz(len(env.pool.edges),
                                              device_ghz=env.cfg["device"]["f_local"])
        acc = prov.access_mbps()
        for e, f in zip(env.pool.edges, speeds):
            e.f = float(f)
            # access link throughput is shared; do not scale it by node speed,
            # the radio is the bottleneck and it is measured directly
            e.bandwidth = acc
        env.pool.cloud.wan_bw = prov.wan_mbps()

    mde.MecDagEnv.reset = reset
    mde.MecDagEnv.step = step

    _STATE["provider"] = prov
    _STATE["applied"] = True
    print("[realtrace] " + str(prov.summary()))
    return prov


def apply_patch(cfg: dict) -> Optional[RealTraceParams]:
    """Idempotent entry point used by the experiment scripts."""
    if str(cfg.get("env", {}).get("param_source", "synthetic")).lower() \
            != "realtrace":
        return None
    if _STATE["applied"]:
        return _STATE["provider"]          # type: ignore[return-value]
    return _install(cfg)


def provider() -> Optional[RealTraceParams]:
    return _STATE["provider"]              # type: ignore[return-value]


def is_enabled(cfg: dict) -> bool:
    return str(cfg.get("env", {}).get("param_source", "synthetic")).lower() \
        == "realtrace"
