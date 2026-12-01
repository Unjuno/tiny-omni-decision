from __future__ import annotations

import numpy as np
import pytest

from scripts.pretrained_reuse.finalize_robocasa_four_second_group_cv import (
    _macro_task_scene_bootstrap,
    _selected_epoch,
)
from scripts.pretrained_reuse.fit_robocasa_four_second_group_cv import (
    group_folds,
    scene_bootstrap_difference,
)


def test_group_folds_are_deterministic_disjoint_and_cover_every_group():
    rows = [
        {
            "task": task,
            "scene_group": f"scene-{group}",
            "sample_id": f"{task}-{group}-{sample}",
        }
        for group in range(25)
        for task in (("a", "b") if group % 3 == 0 else ("a",))
        for sample in range(1 + group % 4)
    ]

    first = group_folds(rows, n_splits=5, seed=17)
    second = group_folds(rows, n_splits=5, seed=17)

    assert first == second
    assert set(first) == {row["scene_group"] for row in rows}
    assert set(first.values()) == set(range(5))
    assert all(0 <= fold < 5 for fold in first.values())


def test_group_folds_reject_insufficient_groups():
    rows = [{"task": "a", "scene_group": f"scene-{i}"} for i in range(2)]
    with pytest.raises(ValueError, match="fewer scene groups"):
        group_folds(rows, n_splits=3, seed=17)


def test_scene_bootstrap_is_deterministic_and_reports_paired_error_difference():
    groups = [f"scene-{i // 2}" for i in range(20)]
    persistence = np.ones(20, dtype=np.float64)
    learned = np.full(20, 0.75, dtype=np.float64)

    first = scene_bootstrap_difference(learned, persistence, groups, seed=17, replicates=200)
    second = scene_bootstrap_difference(learned, persistence, groups, seed=17, replicates=200)

    assert first == second
    assert first["mean_difference"] == pytest.approx(-0.25)
    assert first["percentile_95_ci"] == pytest.approx([-0.25, -0.25])
    assert first["group_count"] == 10


def test_scene_bootstrap_refuses_single_group():
    with pytest.raises(ValueError, match="at least two independent"):
        scene_bootstrap_difference(np.array([0.1, 0.2]), np.array([0.3, 0.4]), ["same", "same"])


def test_checkpoint_selector_replays_min_delta_and_stops_after_patience():
    history = [
        {"epoch": 1, "inner_validation_normalized_mse": 0.9},
        {"epoch": 2, "inner_validation_normalized_mse": 0.8},
        {"epoch": 3, "inner_validation_normalized_mse": 0.79995},
        {"epoch": 4, "inner_validation_normalized_mse": 0.79},
    ]

    assert _selected_epoch(history) == (4, pytest.approx(0.79))


def test_macro_task_bootstrap_weights_tasks_equally_and_is_deterministic():
    groups = ["a1", "a1", "a2", "a2", "b1", "b1", "b2", "b2"]
    tasks = ["a", "a", "a", "a", "b", "b", "b", "b"]
    left = np.array([0.0] * 4 + [2.0] * 4)
    right = np.array([1.0] * 4 + [1.0] * 4)

    first = _macro_task_scene_bootstrap(left, right, groups, tasks, replicates=200)
    second = _macro_task_scene_bootstrap(left, right, groups, tasks, replicates=200)

    assert first == second
    assert first["macro_task_mean_difference"] == pytest.approx(0.0)
    assert first["percentile_95_ci"] == pytest.approx([0.0, 0.0])
