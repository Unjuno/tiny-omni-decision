import json
from pathlib import Path

import numpy as np

import scripts.evaluate_avps360_sector_path_a as path_a
from scripts.evaluate_avps360_sector_path_a import (
    _metrics,
    _normalize,
    _predict,
    _within_class_permutation,
)

ROOT = Path(__file__).resolve().parents[1]


def test_path_a_manifest_is_cpu_only_and_labels_scope_as_development_data():
    manifest_path = ROOT / "manifests/pretrained_reuse/avps360-sector-path-a-20261208.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["status"] == "development_only_grouped_cross_validation"
    assert manifest["source_scope"].startswith("49 source-TRAIN")
    assert manifest["evaluation"]["device"] == "CPU"
    assert manifest["evaluation"]["gpu_used"] is False
    assert manifest["results"]["audio_video"]["expected_sector_occupancy"] < (
        manifest["results"]["video_only"]["expected_sector_occupancy"]
    )
    assert any("not blind" in item for item in manifest["limitations"])


def test_soft_target_metrics_report_mode_accuracy_and_expected_occupancy():
    target = np.asarray([[0.75, 0.25] + [0.0] * 6, [0.1, 0.9] + [0.0] * 6])
    probability = np.asarray([[0.6, 0.4] + [0.0] * 6, [0.2, 0.8] + [0.0] * 6])

    result = _metrics(probability, target, np.asarray([0, 1]))

    assert result["top1_mode_accuracy"] == 1.0
    assert result["expected_sector_occupancy"] == 0.825
    assert result["per_class"]["female_speech"]["n"] == 1
    assert result["per_class"]["male_speech"]["n"] == 1


def test_video_only_and_audio_only_scoring_have_eight_fixed_options():
    rng = np.random.default_rng(3)
    audio = rng.normal(size=(2, 4 * 384))
    video = rng.normal(size=(2, 8, 768))
    slots = np.asarray([0, 1])
    params = {
        "bias": np.zeros((5, 8)),
        "audio": np.zeros((5, 4 * 384, 8)),
        "video": np.zeros((5, 768)),
    }

    for arm in ("audio_only", "video_only", "audio_video"):
        probabilities = _predict(arm, audio, video, slots, params)
        assert probabilities.shape == (2, 8)
        assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_normalization_statistics_use_training_rows_only():
    train = np.asarray([[0.0, 2.0], [2.0, 4.0]])
    test_a = np.asarray([[1.0, 3.0]])
    test_b = np.asarray([[1000.0, -1000.0]])

    train_a, _ = _normalize(train, test_a, (0,))
    train_b, _ = _normalize(train, test_b, (0,))

    assert np.array_equal(train_a, train_b)


def test_counterfactual_feature_permutation_preserves_class_distribution():
    class_ids = np.asarray([0, 0, 1, 1, 1, 4])
    permutation = _within_class_permutation(class_ids, seed=17)

    assert np.array_equal(class_ids, class_ids[permutation])
    assert np.array_equal(permutation, _within_class_permutation(class_ids, seed=17))
    assert sorted(permutation.tolist()) == list(range(len(class_ids)))


def test_group_bootstrap_reports_paired_metrics_for_modality_shuffle_controls(monkeypatch):
    monkeypatch.setattr(path_a, "BOOTSTRAP_REPLICATES", 20)
    target = np.eye(8, dtype=np.float64)[[0, 1]]
    good = target.copy()
    bad = np.roll(target, 1, axis=1)
    predictions = {
        arm: {
            "room-a": (probabilities, target),
            "room-b": (probabilities, target),
        }
        for arm, probabilities in {
            "audio_video": good,
            "audio_only": bad,
            "video_only": bad,
            "audio_video_audio_shuffled": bad,
            "audio_video_video_shuffled": bad,
        }.items()
    }

    result = path_a._group_bootstrap(predictions, ["room-a", "room-b"])

    contrast = result["contrasts"]["audio_video_minus_video_shuffled"]
    assert contrast["point_delta"]["expected_sector_occupancy"] > 0
    assert "nll_soft_target" in contrast["percentile_95_intervals"]
