import torch

from coordinators.full_v3_adaptive_fusion import (
    AdaptivePriorFusion,
    masked_standardize,
    cloud_audit,
)


def test_masked_standardize_respects_mask():
    x = torch.tensor([[2.0, 1.0, 1000.0]])
    m = torch.tensor([[True, True, False]])
    z = masked_standardize(x, m)
    assert z[0, 2] < -1e8
    assert torch.isfinite(z[0, :2]).all()


def test_coordinator_can_override_actor_cloud_suppression():
    # actor strongly dislikes cloud (last action)
    actor = torch.tensor([[3.0, 2.0, 1.0, -8.0]])
    # coordinator strongly prefers cloud based on candidate/provisional context
    coord = torch.tensor([[-1.0, 0.0, 0.2, 4.0]])
    mask = torch.ones_like(actor, dtype=torch.bool)

    fusion = AdaptivePriorFusion(gate_init=0.85, gate_min=0.05, gate_max=0.95)
    fused, gate, _ = fusion(actor, coord, mask)
    assert int(fused.argmax(-1).item()) == 3
    assert 0.05 < float(gate.item()) < 0.95


def test_no_hardcoded_cloud_preference():
    actor = torch.tensor([[2.0, 1.0, 0.0, -1.0]])
    coord = torch.tensor([[2.0, 1.0, 0.0, -1.0]])
    mask = torch.ones_like(actor, dtype=torch.bool)
    fusion = AdaptivePriorFusion(gate_init=0.50)
    fused, _, _ = fusion(actor, coord, mask)
    assert int(fused.argmax(-1).item()) == 0


def test_cloud_audit_fields():
    actor = torch.tensor([[2.0, 1.0, 0.0, -1.0]])
    coord = torch.tensor([[0.0, 0.5, 0.2, 2.0]])
    final = coord.clone()
    mask = torch.ones_like(actor, dtype=torch.bool)
    d = cloud_audit(actor, coord, final, mask, final_actions=torch.tensor([3]))
    assert d["cloud_available_ratio"] == 1.0
    assert d["actor_cloud_top1_ratio"] == 0.0
    assert d["coordinator_cloud_top1_ratio"] == 1.0
    assert d["final_cloud_action_ratio"] == 1.0
