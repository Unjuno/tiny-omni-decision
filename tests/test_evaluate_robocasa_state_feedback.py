import numpy as np
import pytest

from scripts.pretrained_reuse.evaluate_robocasa_state_feedback import (
    _scene_bootstrap_delta,
    denormalize_predictions,
    replace_predicted_history,
)


def test_replace_predicted_history_uses_matching_timestamps_without_mutating_source():
    original = np.zeros((4, 16), dtype=np.float32)
    predicted = np.full(16, 3.0, dtype=np.float32)
    result, replaced = replace_predicted_history(original, [0, 20, 40, 60], {20: predicted})

    assert replaced == 1
    assert np.array_equal(result[1], predicted)
    assert np.count_nonzero(result[[0, 2, 3]]) == 0
    assert np.count_nonzero(original) == 0


def test_replace_predicted_history_rejects_invalid_feedback_shape_or_values():
    with pytest.raises(ValueError, match="finite and 16-dimensional"):
        replace_predicted_history(
            np.zeros((4, 16), dtype=np.float32), [0, 20, 40, 60], {20: np.zeros(15)}
        )
    with pytest.raises(ValueError, match="finite and 16-dimensional"):
        replace_predicted_history(
            np.zeros((4, 16), dtype=np.float32),
            [0, 20, 40, 60],
            {20: np.full(16, np.nan)},
        )


def test_paired_scene_bootstrap_is_deterministic_and_uses_feedback_minus_teacher():
    records = [
        {"scene_group": "scene-a", "task": "task"},
        {"scene_group": "scene-b", "task": "task"},
    ]
    targets = np.zeros((2, 2), dtype=np.float32)
    teacher = np.zeros_like(targets)
    feedback = np.ones_like(targets)
    kwargs = {
        "records": records,
        "action_target": targets,
        "teacher_action": teacher,
        "feedback_action": feedback,
        "future_target": targets,
        "teacher_future": teacher,
        "feedback_future": feedback,
        "seed": 17,
        "replicates": 100,
    }
    first = _scene_bootstrap_delta(**kwargs)
    second = _scene_bootstrap_delta(**kwargs)

    assert first == second
    assert first["scene_groups"] == 2
    assert first["difference_direction"].startswith("state_feedback_minus_teacher_forced")
    assert first["macro_task_action_mae_delta_95_ci"] == [1.0, 1.0]
    assert first["macro_task_future_state_mae_delta_95_ci"] == [1.0, 1.0]


def test_denormalize_predictions_restores_source_units():
    normalized = np.asarray([[0.0, 2.0], [-1.0, 0.5]], dtype=np.float32)
    mean = np.asarray([10.0, -4.0], dtype=np.float32)
    std = np.asarray([2.0, 3.0], dtype=np.float32)

    actual = denormalize_predictions(normalized, mean, std)

    assert np.allclose(actual, [[10.0, 2.0], [8.0, -2.5]])


def test_denormalize_predictions_rejects_mismatched_dimensions():
    with pytest.raises(ValueError, match="dimensions differ"):
        denormalize_predictions(np.zeros((2, 3)), np.zeros(2), np.ones(2))
