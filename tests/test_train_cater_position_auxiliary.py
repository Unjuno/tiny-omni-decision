from __future__ import annotations

import torch

from scripts.pretrained_reuse.train_cater_dinov2_count_readouts import CountReadout
from scripts.pretrained_reuse.train_cater_position_auxiliary import (
    PositionAuxiliaryReadout,
    _visible_smooth_l1,
)


def test_position_readout_preserves_seeded_decision_initialization() -> None:
    torch.manual_seed(17)
    decision_only = CountReadout("lstm")
    torch.manual_seed(17)
    multitask = PositionAuxiliaryReadout()

    for name, value in decision_only.state_dict().items():
        assert torch.equal(value, multitask.decision.state_dict()[name])


def test_position_readout_shapes_and_both_losses_reach_shared_lstm() -> None:
    torch.manual_seed(17)
    model = PositionAuxiliaryReadout()
    sequence = torch.randn(4, 7, 384)
    logits, positions = model(sequence)
    labels = torch.tensor([4, 5, 6, 7])
    target_positions = torch.randn(4, 10, 3)
    visibility = torch.ones(4, 10, dtype=torch.bool)
    decision_loss = torch.nn.functional.cross_entropy(logits, labels)
    position_loss = _visible_smooth_l1(positions, target_positions, visibility)
    (decision_loss + position_loss).backward()

    assert logits.shape == (4, 11)
    assert positions.shape == (4, 10, 3)
    assert model.decision.temporal.weight_ih_l0.grad is not None
    assert model.position_head.weight.grad is not None


def test_invisible_objects_do_not_contribute_to_position_loss() -> None:
    prediction = torch.zeros(2, 3, 3)
    target = torch.zeros_like(prediction)
    visible = torch.tensor([[True, False, False], [True, False, False]])
    reference = _visible_smooth_l1(prediction, target, visible)
    target[:, 1:] = 1000

    assert torch.equal(reference, _visible_smooth_l1(prediction, target, visible))
