from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scripts.train_robocasa_temporal_decision_probe import (  # noqa: E402
    TemporalDecisionNet,
    _stage_persistence_probabilities,
)


def test_concat_and_cross_attention_readouts_have_valid_shapes() -> None:
    inputs = {
        "video": torch.zeros(2, 8, 768),
        "state": torch.zeros(2, 8, 16),
        "task_one_hot": torch.zeros(2, 17),
        "progress": torch.zeros(2),
    }
    for mode, multitask in (
        ("concat_stage_only", False),
        ("cross_attention_stage_only", False),
        ("cross_attention_multitask", True),
    ):
        model = TemporalDecisionNet(mode, multitask=multitask, task_count=17)
        stage_logits, gripper_logits, latent = model(**inputs)
        assert stage_logits.shape == (2, 6)
        assert latent.shape == (2, 64)
        assert (gripper_logits is not None) is multitask
        if gripper_logits is not None:
            assert gripper_logits.shape == (2, 2)


def test_readouts_only_register_parameters_used_by_their_variant() -> None:
    state_only = TemporalDecisionNet("state_only", task_count=17)
    video_only = TemporalDecisionNet("video_only", task_count=17)
    cross_attention = TemporalDecisionNet("cross_attention_stage_only", task_count=17)
    assert not hasattr(state_only, "video_projection")
    assert not hasattr(state_only, "video_to_state")
    assert not hasattr(video_only, "state_projection")
    assert not hasattr(video_only, "state_to_video")
    assert hasattr(cross_attention, "video_to_state")
    assert hasattr(cross_attention, "state_to_video")


def test_stage_persistence_uses_train_transitions_and_returns_probabilities() -> None:
    probabilities = _stage_persistence_probabilities(
        current_train=np.asarray([58, 58, 59]),
        future_train=np.asarray([59, 58, 61]),
        current_validation=np.asarray([58, 59]),
    )
    assert probabilities.shape == (2, 6)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert probabilities[1, 3] > probabilities[1, 0]


def test_distinct_output_losses_backpropagate_through_shared_cross_attention_latent() -> None:
    torch.manual_seed(17)
    model = TemporalDecisionNet("cross_attention_multitask", multitask=True, task_count=17)
    inputs = {
        "video": torch.randn(2, 8, 768),
        "state": torch.randn(2, 8, 16),
        "task_one_hot": torch.zeros(2, 17),
        "progress": torch.zeros(2),
    }
    stage_logits, gripper_logits, latent = model(**inputs)
    stage_loss = torch.nn.functional.cross_entropy(stage_logits, torch.tensor([0, 1]))
    gripper_loss = torch.nn.functional.cross_entropy(gripper_logits, torch.tensor([0, 1]))
    stage_gradient = torch.autograd.grad(stage_loss, latent, retain_graph=True)[0]
    gripper_gradient = torch.autograd.grad(gripper_loss, latent, retain_graph=True)[0]
    (stage_loss + gripper_loss).backward()
    assert torch.isfinite(stage_gradient).all()
    assert torch.isfinite(gripper_gradient).all()
    assert model.video_to_state.in_proj_weight.grad is not None
    assert model.state_to_video.in_proj_weight.grad is not None
