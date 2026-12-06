from __future__ import annotations

import pytest


def test_shared_cross_attention_scores_options_and_backpropagates() -> None:
    torch = pytest.importorskip("torch")
    from scripts.pretrained_reuse.snapshot_serengeti_cross_attention_model import (
        SnapshotCrossAttentionDecision,
    )

    torch.manual_seed(17)
    model = SnapshotCrossAttentionDecision()
    image = torch.randn(2, 257, 384)
    options = torch.randn(2, 3, 384)
    scores = model(image, options, task="count")
    assert scores.shape == (2, 3)
    assert torch.isfinite(scores).all()
    scores.sum().backward()
    assert model.image_projection[0].weight.grad is not None
    assert torch.isfinite(model.image_projection[0].weight.grad).all()
    assert model.output_heads["count"][-1].weight.grad is not None
    assert model.output_heads["presence"][-1].weight.grad is None


def test_option_scores_are_permutation_equivariant() -> None:
    torch = pytest.importorskip("torch")
    from scripts.pretrained_reuse.snapshot_serengeti_cross_attention_model import (
        SnapshotCrossAttentionDecision,
    )

    torch.manual_seed(17)
    model = SnapshotCrossAttentionDecision().eval()
    image = torch.randn(1, 257, 384)
    options = torch.randn(1, 4, 384)
    permutation = torch.tensor([2, 0, 3, 1])
    original = model(image, options, task="presence")
    reordered = model(image, options[:, permutation], task="presence")
    torch.testing.assert_close(reordered, original[:, permutation])


def test_model_has_separate_task_heads_and_bounded_capacity() -> None:
    pytest.importorskip("torch")
    from scripts.pretrained_reuse.snapshot_serengeti_cross_attention_model import (
        SnapshotCrossAttentionDecision,
        trainable_parameter_count,
    )

    model = SnapshotCrossAttentionDecision()
    assert set(model.output_heads) == {"presence", "count"}
    assert trainable_parameter_count(model) < 500_000
