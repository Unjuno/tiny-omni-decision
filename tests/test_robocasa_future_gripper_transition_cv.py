import numpy as np
import pytest

from scripts.pretrained_reuse.audit_robocasa_future_gripper_transition_cv import (
    binary_metrics,
    stable_group_folds,
)


def test_scene_groups_stay_together_and_fold_assignment_is_deterministic():
    groups = [f"scene-{index}" for index in range(30) for _ in range(index % 3 + 1)]
    first = stable_group_folds(groups)
    second = stable_group_folds(groups)

    assert np.array_equal(first, second)
    assert len(set(first)) == 5
    by_group = {}
    for group, fold in zip(groups, first, strict=True):
        by_group.setdefault(group, set()).add(int(fold))
    assert all(len(folds) == 1 for folds in by_group.values())


def test_group_fold_assignment_requires_enough_independent_groups():
    with pytest.raises(ValueError, match="fewer independent groups"):
        stable_group_folds(["a", "b", "c", "d"], n_splits=5)


def test_binary_metrics_include_transition_and_calibration_quality():
    result = binary_metrics(np.asarray([0, 1]), np.asarray([[0.8, 0.2], [0.1, 0.9]]))

    assert result["accuracy"] == 1.0
    assert result["balanced_accuracy"] == 1.0
    assert result["transition_recall"] == 1.0
    assert result["nll"] == pytest.approx((-np.log(0.8) - np.log(0.9)) / 2)
