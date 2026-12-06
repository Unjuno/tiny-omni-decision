import numpy as np
import pytest

from scripts.audit_robocasa365_stage_progress import (
    gaussian_class_probabilities,
    normalized_progress,
    split_groups,
    uniform_baseline_metrics,
)


def test_scene_group_split_is_deterministic_and_disjoint():
    groups = [f"scene-{index}" for index in range(40)]
    first = split_groups(groups, seed=17, validation_group_count=8)
    second = split_groups(list(reversed(groups)), seed=17, validation_group_count=8)

    assert first == second
    assert len(first["validation_groups"]) == 8
    assert set(first["train_groups"]).isdisjoint(first["validation_groups"])
    assert set(first["train_groups"]) | set(first["validation_groups"]) == set(groups)


def test_normalized_progress_requires_strictly_increasing_timestamps():
    elapsed, progress = normalized_progress(np.array([2.0, 3.0, 7.0]))

    np.testing.assert_allclose(elapsed, [0.0, 1.0, 5.0])
    np.testing.assert_allclose(progress, [0.0, 0.2, 1.0])
    with pytest.raises(ValueError, match="strictly increasing"):
        normalized_progress(np.array([2.0, 3.0, 3.0]))


def test_gaussian_temporal_baseline_returns_normalized_probabilities():
    probabilities, _ = gaussian_class_probabilities(
        np.array([0.0, 0.1, 0.9, 1.0]),
        ["early", "early", "late", "late"],
        np.array([0.05, 0.95]),
        ["early", "late"],
        variance_floor=0.01,
    )

    assert probabilities.shape == (2, 2)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert probabilities[0].argmax() == 0
    assert probabilities[1].argmax() == 1


def test_uniform_accuracy_uses_expected_random_choice_not_class_order_tie_break():
    metrics = uniform_baseline_metrics(
        ["done", "pick", "pick", "place"], ["done", "execute", "pick", "place"]
    )

    assert metrics["accuracy"] == pytest.approx(0.25)
    assert metrics["macro_accuracy"] == pytest.approx(0.25)
    assert metrics["ece15"] is None
    assert metrics["reliability_bins"] == []
    assert metrics["nll"] == pytest.approx(np.log(4))
    assert metrics["brier"] == pytest.approx(0.75)
    assert metrics["mean_confidence"] == pytest.approx(0.25)
