import numpy as np
import pytest

pytest.importorskip("torch")

import torch  # noqa: E402

from tiny_omni_decision.vizwiz_path_a import (
    VizWizFusionReadout,
    classification_metrics,
    equal_group_sample_weights,
    group_macro_metrics,
    grouped_bootstrap_delta,
    image_derangement,
)


def test_fusion_readout_has_separate_text_image_and_paired_modes():
    torch.manual_seed(17)
    model = VizWizFusionReadout().eval()
    question = torch.randn(3, 384)
    images = torch.randn(3, 17, 384)

    text_logits, text_gate = model(question, images, mode="text_only")
    text_zero_logits, _ = model(question, torch.zeros_like(images), mode="text_only")
    image_logits, image_gate = model(question, images, mode="image_only")
    image_zero_q_logits, _ = model(torch.zeros_like(question), images, mode="image_only")
    paired_logits, paired_gate = model(question, images, mode="paired")

    assert torch.equal(text_logits, text_zero_logits)
    assert torch.equal(image_logits, image_zero_q_logits)
    assert torch.equal(text_gate[:, 0], torch.ones(3))
    assert torch.equal(image_gate[:, 1], torch.ones(3))
    assert torch.allclose(paired_gate.sum(dim=1), torch.ones(3))
    assert paired_logits.shape == (3, 2)
    assert torch.isfinite(paired_logits).all()


def test_classification_metrics_validate_and_report_binary_quality():
    probabilities = np.asarray([[0.9, 0.1], [0.1, 0.9]])
    metrics = classification_metrics(probabilities, np.asarray([0, 1]))
    assert metrics["accuracy"] == 1.0
    assert metrics["nll"] == pytest.approx(-np.log(0.9))
    assert metrics["brier"] == pytest.approx(0.02)
    assert metrics["answerable_accuracy"] == 1.0
    assert metrics["unanswerable_accuracy"] == 1.0
    one_class = classification_metrics(np.asarray([[0.1, 0.9]]), np.asarray([1]))
    assert one_class["answerable_accuracy"] == 1.0
    assert one_class["unanswerable_accuracy"] is None
    with pytest.raises(ValueError, match="invalid binary"):
        classification_metrics(np.asarray([[0.5, 0.4]]), np.asarray([1]))


def test_image_derangement_is_seeded_and_changes_every_row():
    image_indices = np.asarray([1, 1, 2, 2, 3, 3, 4, 4])
    first = image_derangement(image_indices, seed=17)
    second = image_derangement(image_indices, seed=17)
    assert np.array_equal(first, second)
    assert np.all(image_indices[first] != image_indices)


def test_grouped_bootstrap_delta_is_seeded_and_paired():
    targets = np.asarray([0, 1, 0, 1])
    matched = np.asarray([[0.9, 0.1], [0.2, 0.8], [0.9, 0.1], [0.2, 0.8]])
    degraded = np.asarray([[0.4, 0.6], [0.6, 0.4], [0.4, 0.6], [0.6, 0.4]])
    groups = np.asarray(["a", "a", "b", "b"])

    result = grouped_bootstrap_delta(
        matched, degraded, targets, groups, seed=17, repetitions=30
    )
    assert result["group_count"] == 2
    assert result["repetitions"] == 30
    assert result["accuracy_delta_mean"] > 0
    assert result["nll_delta_mean"] < 0
    assert result == grouped_bootstrap_delta(
        matched, degraded, targets, groups, seed=17, repetitions=30
    )


def test_image_derangement_fails_when_images_cannot_be_swapped():
    with pytest.raises(ValueError, match="no full image derangement"):
        image_derangement(np.asarray([1, 1, 1, 2, 2]), seed=1)


def test_question_group_weights_give_every_group_equal_total_mass():
    weights = equal_group_sample_weights(np.asarray(["a", "a", "a", "b", "c", "c"]))
    totals = [weights[:3].sum(), weights[3:4].sum(), weights[4:].sum()]
    assert totals == pytest.approx([2.0, 2.0, 2.0])
    assert weights.sum() == pytest.approx(6.0)
    with pytest.raises(ValueError, match="nonempty"):
        equal_group_sample_weights(np.asarray([], dtype="U1"))


def test_group_macro_metrics_weight_each_question_group_equally():
    probabilities = np.asarray(
        [[0.1, 0.9], [0.1, 0.9], [0.9, 0.1], [0.9, 0.1], [0.9, 0.1]]
    )
    targets = np.asarray([1, 1, 0, 0, 1])
    groups = np.asarray(["frequent", "frequent", "rare", "rare", "rare"])
    result = group_macro_metrics(probabilities, targets, groups)
    assert result["rows"] == 5
    assert result["question_groups"] == 2
    assert result["macro_group_accuracy"] == pytest.approx(5 / 6)
    assert result["macro_group_nll"] == pytest.approx(
        (-np.log(0.9) + (-2 * np.log(0.9) - np.log(0.1)) / 3) / 2
    )
    assert result["groups_accuracy_at_or_below_50pct"] == 0
