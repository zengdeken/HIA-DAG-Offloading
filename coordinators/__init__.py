# Framework-free arbitration core is always importable (numpy only).
from .arbitration import arbitrate, ArbitrationStats, is_edge, edge_of, cloud_action

# The torch coordinator wrapper is guarded so numpy-only environments can still
# import the arbitration core for validation.
try:
    from .intention_arbitration import (IAConfig,
                                         IntentionArbitrationCoordinator,
                                         build_coordinator)
except ModuleNotFoundError:
    pass
