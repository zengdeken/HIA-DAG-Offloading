import numpy as np


class EpisodeMetrics:
    """Collects per-app and system-level metrics for one episode."""

    def __init__(self):
        self.app_records = []
        self.makespan = 0.0

    def add_app(self, app_id, T, E, cost, R, violated, deadline,
                cloud_usage_ratio=0.0):
        self.app_records.append(dict(app_id=app_id, T=T, E=E, cost=cost,
                                     R=R, violated=bool(violated),
                                     deadline=deadline,
                                     cloud_usage_ratio=float(cloud_usage_ratio)))

    def summary(self, edge_busy_times=None, resource_loads=None) -> dict:
        Ts = np.array([r["T"] for r in self.app_records], dtype=float)
        Es = np.array([r["E"] for r in self.app_records], dtype=float)
        Cs = np.array([r["cost"] for r in self.app_records], dtype=float)
        Rs = np.array([r["R"] for r in self.app_records], dtype=float)
        vio = np.array([r["violated"] for r in self.app_records], dtype=float)
        cloud = np.array([r.get("cloud_usage_ratio", 0.0)
                          for r in self.app_records], dtype=float)
        edge_lb = 0.0
        if edge_busy_times is not None and len(edge_busy_times) > 0:
            b = np.asarray(edge_busy_times, dtype=float)
            edge_lb = float(b.std() / (b.mean() + 1e-9))
        resource_lb = 0.0
        if resource_loads is not None and len(resource_loads) > 0:
            b = np.asarray(resource_loads, dtype=float)
            resource_lb = float(b.std() / (b.mean() + 1e-9))
        n = len(self.app_records)
        return dict(
            avg_completion_time=float(Ts.mean()) if n else 0.0,
            makespan=float(self.makespan),
            total_energy=float(Es.sum()) if n else 0.0,
            weighted_cost=float(Cs.mean()) if n else 0.0,
            mean_app_reward=float(Rs.mean()) if n else 0.0,
            app_cost_std=float(Cs.std()) if n else 0.0,
            max_app_cost=float(Cs.max()) if n else 0.0,
            completion_p90=float(np.percentile(Ts, 90)) if n else 0.0,
            deadline_violation_ratio=float(vio.mean()) if n else 0.0,
            task_success_rate=1.0 - (float(vio.mean()) if n else 0.0),
            edge_load_balance_cv=edge_lb,
            resource_load_balance_cv=resource_lb,
            cloud_usage_ratio=float(cloud.mean()) if n else 0.0,
        )
