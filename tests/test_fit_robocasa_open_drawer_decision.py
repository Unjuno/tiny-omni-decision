import numpy as np
import pytest

from scripts.pretrained_reuse.fit_robocasa_open_drawer_decision import (
    action_y_labels,
    apply_standardizer,
    assert_scene_group_integrity,
    candidate_features,
    decision_metrics,
    fit_standardizer,
    observation_features,
)


def test_action_y_labels_respect_deadband_and_robot_frame_axis():
    actions = np.zeros((4, 12), dtype=np.float32)
    actions[:, 6] = [-0.051, -0.05, 0.05, 0.051]
    assert action_y_labels(actions).tolist() == [0, 1, 1, 2]


def test_scene_groups_must_not_cross_splits():
    rows = [
        {"sample_id": "a", "scene_group": "scene-1", "split": "train"},
        {"sample_id": "b", "scene_group": "scene-2", "split": "validation"},
    ]
    assert_scene_group_integrity(rows)
    rows[1]["scene_group"] = "scene-1"
    with pytest.raises(ValueError, match="crosses"):
        assert_scene_group_integrity(rows)


def test_candidate_features_and_train_only_standardizer():
    video = np.arange(2 * 4 * 768, dtype=np.float32).reshape(2, 4, 768)
    state = np.zeros((2, 4, 16), dtype=np.float32)
    instruction = np.ones((2, 384), dtype=np.float32)
    observed = observation_features(video, state, instruction, "video_state_instruction")
    options = np.zeros((3, 384), dtype=np.float32)
    raw = candidate_features(observed, options)
    assert raw.shape == (2, 3, 1984 + 384)
    mean, std = fit_standardizer(raw[:1])
    scaled = apply_standardizer(raw, mean, std)
    assert np.isfinite(scaled).all()
    assert np.allclose(mean, raw[:1].reshape(-1, raw.shape[-1]).mean(axis=0))


def test_decision_metrics_report_calibration_and_class_support():
    metrics = decision_metrics(
        np.array([0, 1, 2]),
        np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]]),
    )
    assert metrics["accuracy"] == 1.0
    assert metrics["balanced_accuracy"] == 1.0
    assert metrics["nll"] > 0
    assert metrics["brier"] > 0
    assert metrics["class_support"] == {"negative_y": 1, "neutral_y": 1, "positive_y": 1}
