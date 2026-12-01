import numpy as np
import pytest

from scripts.pretrained_reuse.analyze_robocasa_shared_branches import paired_group_bootstrap


def test_scene_bootstrap_is_deterministic_and_reports_paired_delta():
    left = [1.0, 2.0, 3.0, 4.0]
    right = [0.5, 1.5, 2.5, 3.5]
    groups = ["scene-a", "scene-a", "scene-b", "scene-b"]
    tasks = ["task-a", "task-a", "task-b", "task-b"]

    first = paired_group_bootstrap(
        left_errors=np.asarray(left),
        right_errors=np.asarray(right),
        group_ids=groups,
        task_names=tasks,
        seed=17,
        replicates=100,
    )
    second = paired_group_bootstrap(
        left_errors=np.asarray(left),
        right_errors=np.asarray(right),
        group_ids=groups,
        task_names=tasks,
        seed=17,
        replicates=100,
    )

    assert first == second
    assert first["right_minus_left"] == -0.5
    assert first["groups"] == 2
    assert first["samples"] == 4


def test_scene_bootstrap_rejects_unpaired_lengths_and_single_group():
    with pytest.raises(ValueError, match="equal lengths"):
        paired_group_bootstrap(
            left_errors=np.asarray([1.0]),
            right_errors=np.asarray([1.0, 2.0]),
            group_ids=["scene-a"],
            task_names=["task-a"],
        )

    with pytest.raises(ValueError, match="at least two"):
        paired_group_bootstrap(
            left_errors=np.asarray([1.0, 2.0]),
            right_errors=np.asarray([1.0, 2.0]),
            group_ids=["scene-a", "scene-a"],
            task_names=["task-a", "task-a"],
        )
