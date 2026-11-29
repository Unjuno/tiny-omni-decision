import pytest
import torch
from torch.nn import functional as F

from tiny_omni_decision.perception_multitask_readout import (
    SharedTemporalActionDecisionScorer,
    build_action_frame_targets,
    masked_action_cross_entropy,
    next_feature_cosine_loss,
    shared_gradient_cosine,
)


def test_decision_and_action_losses_both_reach_the_shared_temporal_encoder():
    torch.manual_seed(17)
    model = SharedTemporalActionDecisionScorer(
        video_dim=12, text_dim=7, hidden_dim=8, action_classes=5, attention_heads=2
    )
    video = torch.randn(3, 8, 12)
    text = torch.randn(3, 3, 7)
    targets = torch.zeros(3, 8, 5)
    targets[0, 1, 2] = 1
    targets[1, 3, 1] = 1
    mask = targets.sum(dim=-1) > 0

    outputs = model(video, text)
    decision_loss = F.cross_entropy(outputs.decision_logits, torch.tensor([0, 1, 2]))
    action_loss = masked_action_cross_entropy(outputs.action_logits, targets, mask)
    prediction_loss = next_feature_cosine_loss(outputs.next_feature_prediction, video)
    cosine = shared_gradient_cosine(
        decision_loss,
        action_loss,
        tuple(model.temporal_encoder.parameters()),
    )
    (decision_loss + action_loss + prediction_loss).backward()

    assert outputs.decision_logits.shape == (3, 3)
    assert outputs.action_logits.shape == (3, 8, 5)
    assert outputs.next_feature_prediction.shape == (3, 7, 12)
    assert torch.isfinite(cosine)
    assert all(parameter.grad is not None for parameter in model.temporal_encoder.parameters())
    assert all(parameter.grad is not None for parameter in model.decision_scorer.parameters())
    assert all(parameter.grad is not None for parameter in model.action_head.parameters())
    assert all(parameter.grad is not None for parameter in model.next_feature_head.parameters())


def test_action_branch_is_causal_and_does_not_see_future_frames():
    torch.manual_seed(23)
    model = SharedTemporalActionDecisionScorer(
        video_dim=12, text_dim=7, hidden_dim=8, action_classes=5, attention_heads=2
    ).eval()
    video = torch.randn(1, 8, 12)
    changed_future = video.clone()
    changed_future[:, 4:] = torch.randn_like(changed_future[:, 4:]) * 10

    with torch.inference_mode():
        original = model.encode_video(video)
        changed = model.encode_video(changed_future)

    assert torch.allclose(original[:, :4], changed[:, :4], atol=0, rtol=0)
    assert not torch.allclose(original[:, 4:], changed[:, 4:])


def test_masked_action_loss_ignores_unlabeled_frames_and_supports_overlapping_labels():
    logits = torch.tensor(
        [
            [[3.0, 0.0, -1.0], [0.0, 5.0, 1.0], [0.0, 1.0, 3.0]],
        ],
        requires_grad=True,
    )
    targets = torch.tensor(
        [[[1.0, 0.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 0.0]]]
    )
    mask = torch.tensor([[True, True, False]])

    loss = masked_action_cross_entropy(logits, targets, mask)
    expected = -(
        F.log_softmax(logits[0, 0], dim=-1)[0]
        + 0.5 * (F.log_softmax(logits[0, 1], dim=-1)[1] + F.log_softmax(logits[0, 1], dim=-1)[2])
    ) / 2
    loss.backward()

    assert torch.allclose(loss, expected)
    assert torch.equal(logits.grad[0, 2], torch.zeros(3))


def test_masked_action_loss_returns_differentiable_zero_without_annotations():
    logits = torch.randn(2, 4, 3, requires_grad=True)
    loss = masked_action_cross_entropy(
        logits, torch.zeros_like(logits), torch.zeros(2, 4, dtype=torch.bool)
    )
    loss.backward()

    assert loss.item() == 0
    assert torch.equal(logits.grad, torch.zeros_like(logits))


def test_next_feature_prediction_uses_detached_teacher_targets():
    prediction = torch.randn(2, 7, 12, requires_grad=True)
    teacher_features = torch.randn(2, 8, 12, requires_grad=True)

    loss = next_feature_cosine_loss(prediction, teacher_features)
    loss.backward()

    assert torch.isfinite(loss)
    assert prediction.grad is not None
    assert teacher_features.grad is None


def test_action_intervals_align_to_the_same_eight_endpoint_inclusive_frames():
    targets, mask, stats = build_action_frame_targets(
        frame_count=15,
        requested_frames=8,
        action_class_to_index={4: 0, 9: 1},
        annotations=[
            {"label_id": 4, "frame_ids": [4, 8]},
            {"label_id": 9, "frame_ids": [5, 7]},
            {"label_id": 4, "frame_ids": [3, 3]},
            {"label_id": 12, "frame_ids": [0, 14]},
            {"label_id": 4, "frame_ids": [10, 18]},
        ],
    )

    assert targets.shape == (8, 2)
    assert targets[2, 0] == 1
    assert targets[3].tolist() == [1.0, 1.0]
    assert targets[4, 0] == 1
    assert mask.tolist() == [False, False, True, True, True, False, False, False]
    assert stats == {
        "segments_total": 5,
        "segments_invalid": 1,
        "segments_unmapped": 1,
        "segments_hit_by_sample": 2,
        "sampled_frames_with_labels": 3,
    }


def test_action_sampler_preserves_repeated_samples_for_a_short_video():
    targets, mask, stats = build_action_frame_targets(
        frame_count=1,
        action_class_to_index={2: 0},
        annotations=[{"label_id": 2, "frame_ids": [0, 0]}],
    )

    assert targets.shape == (8, 1)
    assert mask.all()
    assert stats["segments_hit_by_sample"] == 1


@pytest.mark.parametrize(
    ("targets", "mask", "message"),
    [
        (
            torch.zeros(1, 2, 3),
            torch.tensor([[True, False]]),
            "every supervised frame",
        ),
        (
            torch.tensor([[[1.0, 0, 0], [0.0, 0, 0]]]),
            torch.tensor([[False, False]]),
            "marked unsupervised",
        ),
    ],
)
def test_masked_action_loss_rejects_inconsistent_supervision(targets, mask, message):
    with pytest.raises(ValueError, match=message):
        masked_action_cross_entropy(torch.zeros_like(targets), targets, mask)
