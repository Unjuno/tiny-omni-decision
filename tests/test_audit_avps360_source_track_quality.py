import pytest

from scripts.audit_avps360_source_track_quality import (
    ARMS,
    _room_bootstrap_delta,
    analyze,
)


def _fixture():
    examples = [
        {
            "id": "single",
            "source_split": "train",
            "window_id": "w1",
            "recording": "r1",
            "room": "room1",
            "source_track_count": 1,
            "visible_target_frames": 1,
            "unlocalized_active_frames": 0,
            "target_probabilities": [1.0, 0.0],
        },
        {
            "id": "multiple",
            "source_split": "train",
            "window_id": "w2",
            "recording": "r2",
            "room": "room2",
            "source_track_count": 2,
            "visible_target_frames": 2,
            "unlocalized_active_frames": 1,
            "target_probabilities": [0.5, 0.5],
        },
    ]
    predictions = []
    for example in examples:
        for arm in ARMS:
            probabilities = [1.0, 0.0] if example["id"] == "single" else [0.0, 1.0]
            predictions.append({
                "example_id": example["id"],
                "arm": arm,
                "target_probabilities": example["target_probabilities"],
                "predicted_probabilities": probabilities,
            })
    return examples, predictions


def test_source_track_strata_report_metrics_and_counts():
    examples, predictions = _fixture()

    report = analyze(examples, predictions)

    assert report["examples"] == 2
    assert report["unique_windows"] == 2
    assert report["source_track_count_distribution"] == {"1": 1, "2": 1}
    assert report["target_support_size_distribution"] == {"1": 1, "2": 1}
    assert report["examples_with_unlocalized_active_frames"] == 1
    assert report["strata"]["multiple_class_source_tracks"]["metrics"]["video_only"][
        "expected_target_occupancy"
    ] == 0.5
    assert report["multiple_source_room_bootstrap"]["fusion_minus_video"]["groups"] == 1
    assert report["multiple_source_room_bootstrap"]["fusion_minus_video"]["status"] == (
        "INSUFFICIENT_GROUPS"
    )


def test_rejects_non_train_rows_and_missing_or_duplicate_predictions():
    examples, predictions = _fixture()
    examples[0]["source_split"] = "evaluation"
    with pytest.raises(ValueError, match="source-TRAIN"):
        analyze(examples, predictions)

    examples, predictions = _fixture()
    with pytest.raises(ValueError, match="cover every corpus example"):
        analyze(examples, predictions[:-1])

    examples, predictions = _fixture()
    with pytest.raises(ValueError, match="duplicate prediction"):
        analyze(examples, predictions + [predictions[0]])


def test_rejects_prediction_target_or_probability_mismatch():
    examples, predictions = _fixture()
    predictions[0]["target_probabilities"] = [0.0, 1.0]
    with pytest.raises(ValueError, match="target mismatch"):
        analyze(examples, predictions)

    examples, predictions = _fixture()
    predictions[0]["predicted_probabilities"] = [0.2, 0.2]
    with pytest.raises(ValueError, match="sum to one"):
        analyze(examples, predictions)


def test_room_bootstrap_is_paired_deterministic_and_grouped():
    examples, predictions = _fixture()
    examples[0]["source_track_count"] = 2
    examples[1]["target_probabilities"] = [0.0, 1.0]
    prediction_index = {}
    for prediction in predictions:
        prediction_index.setdefault(prediction["example_id"], {})[
            prediction["arm"]
        ] = prediction["predicted_probabilities"]
    prediction_index["single"]["audio_video"] = [1.0, 0.0]
    prediction_index["single"]["video_only"] = [0.0, 1.0]
    prediction_index["multiple"]["audio_video"] = [0.0, 1.0]
    prediction_index["multiple"]["video_only"] = [1.0, 0.0]

    result = _room_bootstrap_delta(
        examples,
        prediction_index,
        "audio_video",
        "video_only",
        replicates=25,
        seed=17,
    )

    assert result["groups"] == 2
    assert result["replicates"] == 25
    assert result["percentile_95_interval"] == [1.0, 1.0]
