import numpy as np
import pytest

from scripts.pretrained_reuse.robocasa_target_metrics import (
    aggregate_scene_and_episode_metrics,
    paired_scene_bootstrap,
    regression_metrics,
)


def test_regression_metrics_report_raw_and_source_normalized_errors():
    truth = np.asarray([[0.0, 1.0], [2.0, 3.0]])
    prediction = np.asarray([[1.0, 1.0], [2.0, 1.0]])
    result = regression_metrics(truth, prediction, np.zeros(2), np.asarray([1.0, 2.0]))
    assert result["count"] == 2
    assert result["mae"] == 0.75
    assert result["rmse"] == pytest.approx(np.sqrt(1.25))
    assert result["normalized_mae"] == 0.5
    assert result["mae_by_dimension"] == [0.5, 1.0]


def test_regression_metrics_reject_non_finite_predictions():
    with pytest.raises(ValueError, match="non-finite"):
        regression_metrics(
            np.zeros((2, 1)), np.asarray([[np.nan], [0.0]]), np.zeros(1), np.ones(1)
        )


def test_scene_bootstrap_is_paired_reproducible_and_directional():
    full = {"a": 1.0, "b": 2.0, "c": 3.0}
    control = {"a": 2.0, "b": 4.0, "c": 6.0}
    first = paired_scene_bootstrap(full, control, replicates=1000, seed=17)
    second = paired_scene_bootstrap(full, control, replicates=1000, seed=17)
    assert first == second
    assert first["mean_scene_difference"] == 2.0
    assert first["contrast"].startswith("control_mae_minus_full_mae")
    assert first["percentile_95_interval"] == [1.0, 3.0]


def test_scene_bootstrap_rejects_unpaired_scene_keys():
    with pytest.raises(ValueError, match="matching"):
        paired_scene_bootstrap({"a": 1.0}, {"b": 2.0})


def test_action_only_scene_metrics_do_not_claim_untrained_future_state():
    records = [
        {"scene_group": "scene-a", "episode_index": 0},
        {"scene_group": "scene-a", "episode_index": 0},
    ]
    prediction = {
        "action_target": np.zeros((2, 1)),
        "action_prediction": np.ones((2, 1)),
    }
    stats = {
        "action_mean": np.zeros(1),
        "action_std": np.ones(1),
        "future_mean": np.zeros(1),
        "future_std": np.ones(1),
    }
    by_scene, by_episode = aggregate_scene_and_episode_metrics(records, prediction, stats)
    assert by_scene[0]["action"]["mae"] == 1.0
    assert "future_state" not in by_scene[0]
    assert "future_state" not in by_episode[0]
