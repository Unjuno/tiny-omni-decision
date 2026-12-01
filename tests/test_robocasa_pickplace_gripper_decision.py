import numpy as np
import pytest

from scripts.pretrained_reuse.fit_robocasa_pickplace_gripper_decision import (
    _binary_gripper_targets,
    _design_matrices,
    _metrics,
    _paired_group_bootstrap,
)


def test_binary_metrics_are_computed_from_calibrated_probability_rows():
    metrics = _metrics(
        np.asarray([0, 1]),
        np.asarray([[0.8, 0.2], [0.25, 0.75]]),
    )

    assert metrics["count"] == 2
    assert metrics["accuracy"] == 1.0
    assert metrics["nll"] == pytest.approx((-np.log(0.8) - np.log(0.75)) / 2)
    assert metrics["brier"] == pytest.approx((0.2**2 + 0.2**2 + 0.25**2 + 0.25**2) / 2)


def test_binary_metrics_reject_non_normalized_probabilities():
    with pytest.raises(ValueError, match="normalized"):
        _metrics(np.asarray([0]), np.asarray([[0.4, 0.4]]))


def test_current_and_future_gripper_actions_map_to_open_close_consistently():
    actions = np.zeros((2, 12), dtype=np.float32)
    actions[:, 11] = [-1.0, 1.0]

    assert _binary_gripper_targets(actions, expected_rows=2).tolist() == [0, 1]


def test_gripper_target_labels_reject_zero_and_nonfinite_values():
    zero = np.zeros((1, 12), dtype=np.float32)
    with pytest.raises(ValueError, match="zero action"):
        _binary_gripper_targets(zero, expected_rows=1)
    invalid = zero.copy()
    invalid[0, 11] = np.nan
    with pytest.raises(ValueError, match="do not match"):
        _binary_gripper_targets(invalid, expected_rows=1)


def test_input_routes_keep_task_identity_and_expected_modalities():
    records = [
        {"task": "PickPlaceCounterToStove"},
        {"task": "PickPlaceDrawerToCounter"},
    ]
    sample_inputs = {"state_sequences": np.zeros((2, 4, 16), dtype=np.float32)}
    frozen = {
        "unique_video_features": np.ones((8, 768), dtype=np.float32),
        "sample_video_feature_ids": np.asarray([[0, 1, 2, 3], [4, 5, 6, 7]]),
        "text_features": np.ones((2, 384), dtype=np.float32),
        "sample_text_feature_ids": np.asarray([0, 1]),
    }

    matrices = _design_matrices(records, sample_inputs, frozen)

    assert matrices["task_only"].shape == (2, 4)
    assert matrices["task_text"].shape == (2, 4 + 384)
    assert matrices["task_gripper_position"].shape == (2, 4 + 2)
    assert matrices["task_state_without_gripper"].shape == (2, 4 + 14)
    assert matrices["task_state"].shape == (2, 4 + 16)
    assert matrices["task_single_frame"].shape == (2, 4 + 768)
    assert matrices["task_temporal_video"].shape == (2, 4 + 4 * 768)
    assert matrices["task_state_without_gripper_temporal_video"].shape == (
        2,
        4 + 14 + 4 * 768,
    )
    assert matrices["task_state_without_gripper_text_temporal_video"].shape == (
        2,
        4 + 14 + 384 + 4 * 768,
    )
    assert matrices["task_state_text_temporal_video"].shape == (2, 4 + 16 + 384 + 4 * 768)
    assert matrices["task_only"][0, 0] == 1
    assert matrices["task_only"][1, 1] == 1


def test_group_bootstrap_is_deterministic_and_compares_paired_predictions():
    target = np.asarray([0, 1, 0, 1])
    perfect = np.asarray([[0.9, 0.1], [0.1, 0.9], [0.8, 0.2], [0.2, 0.8]])
    reversed_predictions = perfect[:, ::-1]
    groups = ["scene-a", "scene-a", "scene-b", "scene-b"]

    first = _paired_group_bootstrap(target, perfect, reversed_predictions, groups, replicates=50)
    second = _paired_group_bootstrap(target, perfect, reversed_predictions, groups, replicates=50)

    assert first == second
    assert first["groups"] == 2
    assert first["accuracy_difference_ci95"] == [1.0, 1.0]
    assert first["difference_direction"] == "left model minus right model"
