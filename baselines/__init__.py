from .base import RulePolicy, run_episode
from .local_only import LocalOnly
from .cloud_only import CloudOnly
from .nearest_edge import NearestEdge
from .least_loaded import LeastLoaded
from .heft import HEFT
from .list_scheduling import PEFT, CPOP, DLS

RULE_POLICIES = [LocalOnly, CloudOnly, NearestEdge, LeastLoaded, HEFT, PEFT, CPOP, DLS]

# Scheduling heuristics only: the original strong rule baseline plus the three
# additional ones introduced by this overlay.
SCHEDULING_POLICIES = [HEFT, PEFT, CPOP, DLS]
