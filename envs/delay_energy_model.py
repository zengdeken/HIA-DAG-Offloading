"""Latency / energy primitives (doc section 11; v1 section 8)."""
from typing import Tuple

Location = Tuple[str, int]


def transfer_time(data_mb: float, src: Location, dst: Location,
                  pool, share_per_edge=None) -> float:
    if data_mb <= 0 or src == dst:
        return 0.0
    kind_s, kind_d = src[0], dst[0]
    if kind_d == "edge":
        e = pool.edges[dst[1]]
        share = 1
        if share_per_edge is not None:
            share = max(1, share_per_edge.get(dst[1], 1))
        if kind_s == "edge":
            return data_mb / pool.inter_edge_bw
        return data_mb * share / e.bandwidth
    if kind_d == "cloud":
        return pool.cloud.backhaul + data_mb / pool.cloud.wan_bw
    if kind_d == "dev":
        if kind_s == "edge":
            return data_mb / pool.edges[src[1]].bandwidth
        if kind_s == "cloud":
            return pool.cloud.backhaul + data_mb / pool.cloud.wan_bw
    return 0.0


def exec_time(cycles_g: float, f_ghz: float) -> float:
    return cycles_g / f_ghz


def local_compute_energy(cycles_g: float, dev_cfg: dict) -> float:
    return dev_cfg["e_local_per_gcycle"] * cycles_g


def device_tx_energy(upload_seconds: float, dev_cfg: dict) -> float:
    return dev_cfg["p_tx"] * upload_seconds
