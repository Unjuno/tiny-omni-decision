import pytest

from scripts.pretrained_reuse.analyze_robocasa_target_label_quality import (
    summarize,
    validate_records,
)


def _row(sample_id, frame, actions):
    return {
        "sample_id": sample_id,
        "task": "PrepareCoffee",
        "episode_index": 0,
        "scene_group": "layout=1;style=1",
        "query_frame_index": frame,
        "action_target": actions,
        "source_train_global_mean_action_prediction": [0.0] * 12,
        "cross_attention_action_only": {"full": [0.0] * 12},
        "cross_attention_multitask": {"none": [0.0] * 12},
    }


def test_label_quality_summary_reports_degenerate_and_repeated_target_windows():
    first = [0.0] * 12
    second = [0.0] * 12
    second[5] = 0.5
    rows = [_row("coffee:0:60", 60, first), _row("coffee:0:80", 80, second)]

    summary = summarize(rows)["tasks"]["PrepareCoffee"]

    assert summary["window_count"] == 2
    assert summary["episode_count"] == 1
    assert summary["scene_group_count"] == 1
    assert summary["adjacent_sampled_window_pairs_within_episode"] == 1
    assert summary["adjacent_pairs_identical_on_all_12_action_dims"] == 0
    assert summary["action_label_by_dimension"][0]["unique_target_values_exact"] == 1
    assert summary["action_label_by_dimension"][0]["zero_fraction"] == 1.0
    assert summary["action_label_by_dimension"][5]["unique_target_values_exact"] == 2


def test_validation_rejects_duplicate_ids_and_malformed_prediction_hash():
    rows = [_row("same", 60, [0.0] * 12), _row("same", 80, [0.0] * 12)]

    with pytest.raises(ValueError, match="not unique"):
        validate_records(rows, "a" * 64)
    with pytest.raises(ValueError, match="SHA-256"):
        validate_records([_row("unique", 60, [0.0] * 12)], "bad")
