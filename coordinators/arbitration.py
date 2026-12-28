"""Framework-free capacity-aware intention arbitration.

The base policy produces an independent intention for every ready task.  This
module resolves synchronous contention before execution.  Edge servers are
capacity constrained; the cloud can optionally be constrained as well.  Local
execution is uncapped because each application owns its device queue.

This file implements the *heuristic* IA baseline.  Admission is ordered by a
DAG urgency score and policy preference, while overflow tasks are rerouted to
another feasible resource using the policy logits.  The learned coordinator is
implemented separately so the heuristic and learned variants remain clean
ablations.
"""
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

LOCAL = 0


def is_edge(a: int, M: int) -> bool:
    return 1 <= a <= M


def edge_of(a: int) -> int:
    return a - 1


def cloud_action(M: int) -> int:
    return M + 1


@dataclass
class ArbitrationStats:
    n_ready: int = 0
    n_intended_edge: int = 0
    n_intended_cloud: int = 0
    n_overflow: int = 0
    n_rerouted_edge: int = 0
    n_rerouted_cloud: int = 0
    n_rerouted_local: int = 0
    per_server_admitted: List[int] = field(default_factory=list)
    cloud_admitted: int = 0

    @property
    def conflict_rate(self) -> float:
        shared_intentions = self.n_intended_edge + self.n_intended_cloud
        return self.n_overflow / max(shared_intentions, 1)


def _action_has_capacity(a: int, M: int, edge_remaining: np.ndarray,
                         cloud_remaining: Optional[int]) -> bool:
    if is_edge(a, M):
        return edge_remaining[edge_of(a)] > 0
    if a == cloud_action(M) and cloud_remaining is not None:
        return cloud_remaining > 0
    return True


def _fallback(i: int, intended_a: int, logits: np.ndarray,
              ready_mask: np.ndarray, edge_remaining: np.ndarray, M: int,
              cloud_remaining: Optional[int], epsilon: float, rng) -> int:
    """Choose a feasible alternative for an overflow task.

    The heuristic IA uses the actor's own preference ordering for fallback.  A
    finite cloud is treated exactly like a shared capacity-constrained resource.
    """
    feas = []
    for a in range(M + 2):
        if a == intended_a or not bool(ready_mask[i, a]):
            continue
        if not _action_has_capacity(a, M, edge_remaining, cloud_remaining):
            continue
        feas.append(a)

    if not feas:
        # Local is guaranteed feasible by the environment mask.
        if bool(ready_mask[i, LOCAL]):
            return LOCAL
        return intended_a
    if epsilon > 0.0 and rng.random() < epsilon:
        return int(rng.choice(feas))
    return int(max(feas, key=lambda a: float(logits[i, a])))


def _admission_order(cands, urgency, logits, action, epsilon, rng):
    if epsilon > 0.0 and rng.random() < epsilon:
        return list(rng.permutation(np.asarray(cands)))
    return sorted(
        cands,
        key=lambda i: (float(urgency[i]), float(logits[i, action])),
        reverse=True,
    )


def arbitrate(intended: np.ndarray, logits: np.ndarray, ready_mask: np.ndarray,
              free_slots: np.ndarray, urgency: Optional[np.ndarray] = None,
              epsilon: float = 0.0, rng: Optional[np.random.Generator] = None,
              cloud_slots: Optional[int] = None):
    """Project intentions onto a capacity-feasible joint action.

    Parameters
    ----------
    intended : [R]
        Sampled intention action for each ready task.
    logits : [R, M+2]
        Actor logits, used only as a heuristic tie-break/fallback preference.
    ready_mask : [R, M+2]
        Per-task physical action mask.
    free_slots : [M]
        Edge admission capacities at the decision epoch.
    urgency : [R], optional
        DAG urgency used by the heuristic admission rule.
    cloud_slots : int, optional
        Remaining cloud admission capacity. ``None`` preserves the old
        unlimited-cloud behaviour for standalone tests/ablations.
    """
    intended = np.asarray(intended).astype(int)
    R = intended.shape[0]
    M = int(free_slots.shape[0])
    CLOUD = cloud_action(M)
    executed = intended.copy()
    edge_remaining = np.asarray(free_slots).astype(int).copy()
    cloud_remaining = None if cloud_slots is None else max(0, int(cloud_slots))
    urgency = np.zeros(R, dtype=float) if urgency is None else np.asarray(urgency)
    rng = rng or np.random.default_rng()

    st = ArbitrationStats(n_ready=R)
    st.n_intended_edge = int(sum(is_edge(int(a), M) for a in intended))
    st.n_intended_cloud = int(np.sum(intended == CLOUD))

    overflow: List[int] = []

    # Edge admission.
    for m in range(M):
        action = m + 1
        cands = [i for i in range(R) if intended[i] == action]
        if not cands:
            continue
        cap = int(edge_remaining[m])
        if len(cands) <= cap:
            edge_remaining[m] -= len(cands)
            continue
        order = _admission_order(cands, urgency, logits, action, epsilon, rng)
        overflow.extend(int(i) for i in order[cap:])
        st.n_overflow += max(0, len(order) - cap)
        edge_remaining[m] = 0

    # Cloud admission when cloud capacity is finite.
    if cloud_remaining is not None:
        cands = [i for i in range(R) if intended[i] == CLOUD]
        if len(cands) <= cloud_remaining:
            cloud_remaining -= len(cands)
        else:
            order = _admission_order(cands, urgency, logits, CLOUD, epsilon, rng)
            overflow.extend(int(i) for i in order[cloud_remaining:])
            st.n_overflow += max(0, len(order) - cloud_remaining)
            cloud_remaining = 0

    # Overflow is handled in urgency order so urgent tasks see spare alternatives
    # first; this is the defining heuristic of Heuristic-IA.
    overflow = sorted(set(overflow), key=lambda i: float(urgency[i]), reverse=True)
    for i in overflow:
        choice = _fallback(
            i, int(intended[i]), logits, ready_mask, edge_remaining, M,
            cloud_remaining, epsilon, rng,
        )
        executed[i] = choice
        if is_edge(choice, M):
            edge_remaining[edge_of(choice)] -= 1
            st.n_rerouted_edge += 1
        elif choice == CLOUD:
            if cloud_remaining is not None:
                cloud_remaining -= 1
            st.n_rerouted_cloud += 1
        else:
            st.n_rerouted_local += 1

    st.per_server_admitted = [int((executed == m + 1).sum()) for m in range(M)]
    st.cloud_admitted = int(np.sum(executed == CLOUD))
    return executed, st
