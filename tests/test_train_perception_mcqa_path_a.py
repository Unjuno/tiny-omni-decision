import json

import numpy as np
import pytest
import torch

import scripts.train_perception_mcqa_path_a as trainer
from scripts.train_perception_mcqa_path_a import (
    _manifest_path_string,
    _without_prediction_arrays,
    categorical_metrics,
    equal_logit_mean,
    metrics_by_reasoning,
    paired_video_group_bootstrap,
    paired_video_group_bootstrap_by_reasoning,
    uniform_chance_metrics,
)


def test_manifest_wsl_paths_translate_only_for_windows_consumers():
    assert (
        _manifest_path_string("/mnt/d/CodexArtifacts/features/video.npy", windows=True)
        == "D:/CodexArtifacts/features/video.npy"
    )
    assert (
        _manifest_path_string("/mnt/c/CodexWorktrees/repo/file.npy", windows=True)
        == "C:/CodexWorktrees/repo/file.npy"
    )
    assert (
        _manifest_path_string("/mnt/d/CodexArtifacts/features/video.npy", windows=False)
        == "/mnt/d/CodexArtifacts/features/video.npy"
    )


def test_metrics_compute_three_choice_metrics_and_task_macro():
    logits = np.asarray([[3.0, 0.0, -1.0], [0.0, 2.0, -1.0], [0.0, 2.0, -1.0]])
    targets = np.asarray([0, 1, 2])
    metrics = categorical_metrics(logits, targets)
    assert metrics["count"] == 3
    assert metrics["accuracy"] == 2 / 3
    assert metrics["nll"] > 0
    assert metrics["brier"] > 0
    assert 0 <= metrics["ece_10"] <= 1
    assert metrics["probabilities"].shape == (3, 3)
    assert metrics["prediction"].tolist() == [0, 1, 1]

    by_task = metrics_by_reasoning(logits, targets, ["a", "a", "b"])
    assert by_task["reasoning_counts"] == {"a": 2, "b": 1}
    assert by_task["macro_reasoning"]["accuracy"] == 0.5
    assert uniform_chance_metrics(12) == {
        "count": 12,
        "accuracy_expected": 1 / 3,
        "nll": np.log(3.0),
        "brier": 2 / 3,
        "ece_10_expected": 0.0,
        "mean_confidence": 1 / 3,
    }


def test_history_serialization_removes_large_prediction_arrays_recursively():
    value = {
        "overall": {
            "accuracy": 1.0,
            "prediction": np.asarray([1]),
            "probabilities": np.ones((1, 3)),
        },
        "nested": [{"nll": 0.2, "prediction": np.asarray([0])}],
    }
    compact = _without_prediction_arrays(value)
    assert compact == {"overall": {"accuracy": 1.0}, "nested": [{"nll": 0.2}]}


def test_equal_logit_mean_requires_aligned_scores_and_is_fixed_arithmetic_mean():
    left = np.asarray([[1.0, 0.0, -1.0]])
    right = np.asarray([[0.0, 2.0, -1.0]])
    assert equal_logit_mean([left, right]).tolist() == [[0.5, 1.0, -1.0]]
    with np.testing.assert_raises(ValueError):
        equal_logit_mean([left])
    with np.testing.assert_raises(ValueError):
        equal_logit_mean([left, np.zeros((2, 3))])


def test_paired_video_bootstrap_is_grouped_and_reproducible():
    targets = np.asarray([0, 0, 0, 0])
    reference = np.asarray([[2, 0, 0], [0, 2, 0], [2, 0, 0], [0, 2, 0]])
    perturbed = np.asarray([[2, 0, 0], [2, 0, 0], [0, 2, 0], [0, 2, 0]])
    videos = ["video-a", "video-a", "video-b", "video-b"]

    result = paired_video_group_bootstrap(
        reference, perturbed, targets, videos, repetitions=200, seed=41
    )
    repeated = paired_video_group_bootstrap(
        reference, perturbed, targets, videos, repetitions=200, seed=41
    )
    assert result == repeated
    assert result["delta_accuracy_perturbed_minus_reference"] == 0
    assert result["bootstrap_replicates"] == 200
    assert "video_id" in result["resampling_unit"]


def test_paired_video_bootstrap_reports_per_reasoning_type_and_video_support():
    targets = np.asarray([0, 1, 0, 1, 2, 2])
    reference = np.asarray(
        [[2, 0, 0], [0, 2, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2], [0, 0, 2]]
    )
    perturbed = np.asarray(
        [[0, 2, 0], [0, 2, 0], [2, 0, 0], [2, 0, 0], [0, 0, 2], [2, 0, 0]]
    )
    videos = ["a", "a", "b", "b", "c", "d"]
    types = ["descriptive", "descriptive", "descriptive", "descriptive", "predictive", "predictive"]

    result = paired_video_group_bootstrap_by_reasoning(
        reference, perturbed, targets, videos, types, repetitions=100, seed=41
    )

    assert set(result) == {"descriptive", "predictive"}
    assert result["descriptive"]["count"] == 4
    assert result["descriptive"]["unique_video_groups"] == 2
    assert result["predictive"]["count"] == 2
    assert result["predictive"]["unique_video_groups"] == 2
    assert result["predictive"]["delta_accuracy_perturbed_minus_reference"] == -0.5
    assert result["predictive"]["bootstrap_replicates"] == 100
    assert "video_id" in result["predictive"]["resampling_unit"]


@pytest.mark.parametrize("model_name", ["video_only", "lstm_cross_attention"])
def test_short_cpu_training_smoke_writes_best_final_history_and_predictions(
    tmp_path, monkeypatch, model_name
):
    monkeypatch.setattr(trainer, "TOTAL_UPDATES", 2)
    monkeypatch.setattr(trainer, "EVALUATION_INTERVAL", 1)
    monkeypatch.setattr(trainer, "BATCH_SIZE", 4)
    rows = []
    for index in range(4):
        rows.append(
            {
                "sample_id": f"sample-{index}",
                "video_id": f"video-{index // 2}",
                "reasoning_type": "temporal" if index < 2 else "spatial",
                "target": index % 3,
                "video": np.full((8, 768), index / 4, dtype=np.float32),
                "text": np.full((3, 256), index / 5, dtype=np.float32),
            }
        )
    result = trainer._fit_arm(
        name=model_name,
        train_rows=rows,
        validation_rows=rows,
        output=tmp_path,
        device=torch.device("cpu"),
    )
    assert result["updates_completed"] == 2
    assert result["best_step"] in (1, 2)
    assert (tmp_path / model_name / "best.pt").is_file()
    assert (tmp_path / model_name / "final.pt").is_file()
    history = [
        json.loads(line) for line in (tmp_path / "training_history.jsonl").read_text().splitlines()
    ]
    assert len(history) == 2
    assert all("probabilities" not in row["validation"]["temporal"] for row in history)
    assert all(row["update_interval_optimizer_steps"] == 1 for row in history)
    assert all(row["validation_seconds"] >= 0 for row in history)
    assert result["selected_validation"]["overall"]["count"] == 4
    predictions = (tmp_path / model_name / "validation-predictions.jsonl").read_text()
    assert len(predictions.splitlines()) == 4
    assert len(result["prediction_file_sha256"]) == 64
