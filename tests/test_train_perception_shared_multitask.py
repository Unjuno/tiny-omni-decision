import hashlib
import json
import zipfile

import numpy as np
import pytest
import torch

from scripts import train_perception_shared_multitask as trainer
from tiny_omni_decision.perception_multitask_readout import SharedTemporalActionDecisionScorer


def test_load_action_annotations_checks_archive_and_source_split(tmp_path, monkeypatch):
    source = {
        "video_1": {
            "metadata": {"video_id": "video_1", "split": "train", "num_frames": 15},
            "action_localisation": [{"label_id": 4, "frame_ids": [4, 8]}],
        }
    }
    content = json.dumps(source, separators=(",", ":")).encode()
    archive_path = tmp_path / "train.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("all_train.json", content)
    monkeypatch.setattr(trainer, "TRAIN_ALL_JSON_SHA256", hashlib.sha256(content).hexdigest())

    rows, manifest = trainer._load_action_annotations(
        archive_path,
        expected_archive_sha256=trainer.sha256_file(archive_path),
        member="all_train.json",
        split="train",
        expected_video_ids={"video_1"},
    )

    assert rows["video_1"]["annotations"] == source["video_1"]["action_localisation"]
    assert manifest["matched_feature_video_count"] == 1
    assert manifest["member_sha256"] == hashlib.sha256(content).hexdigest()


def test_build_action_rows_keeps_only_videos_with_sampled_positive_labels():
    source_rows = {
        "video_1": {
            "metadata": {"num_frames": 15},
            "annotations": [{"label_id": 9, "frame_ids": [5, 7]}],
        },
        "video_2": {
            "metadata": {"num_frames": 15},
            "annotations": [{"label_id": 9, "frame_ids": [3, 3]}],
        },
    }
    features = {"video_1": np.zeros((8, 768), np.float32), "video_2": np.ones((8, 768), np.float32)}

    rows, stats = trainer._build_action_rows(
        source_rows=source_rows,
        video_features=features,
        class_to_index={9: 0},
    )

    assert [row["video_id"] for row in rows] == ["video_1"]
    assert rows[0]["targets"].shape == (8, 1)
    assert rows[0]["mask"].tolist() == [False, False, False, True, False, False, False, False]
    assert stats["segments_total"] == 2
    assert stats["segments_hit_by_sample"] == 1


def test_action_metrics_are_explicitly_scoped_to_annotated_frames():
    logits = np.asarray([[[8.0, 0.0], [0.0, 8.0]]], dtype=np.float32)
    targets = np.asarray([[[1.0, 0.0], [1.0, 1.0]]], dtype=np.float32)
    mask = np.asarray([[True, True]])

    result = trainer._action_metrics(logits, targets, mask, ["video_1"])

    assert result["metric_scope"] == (
        "conditional classification at sampled frames with source action labels"
    )
    assert result["count_annotated_frames"] == 2
    assert result["accuracy_any_annotated_label"] == 1.0
    assert result["unique_videos_with_action_labels"] == 1


@pytest.mark.parametrize(
    "arm", ["decision_plus_action", "decision_plus_next_feature"]
)
def test_gradient_norm_weight_is_calibrated_without_validation_data(arm):
    torch.manual_seed(17)
    model = SharedTemporalActionDecisionScorer(
        video_dim=12, text_dim=7, hidden_dim=8, action_classes=3, attention_heads=2
    )
    decision_video = torch.randn(4, 8, 12)
    decision_text = torch.randn(4, 3, 7)
    decision_targets = torch.tensor([0, 1, 2, 0])
    action_video = torch.randn(3, 8, 12)
    action_targets = torch.zeros(3, 8, 3)
    action_targets[:, 2, 1] = 1
    action_mask = action_targets.sum(dim=-1) > 0

    weight, diagnostics = trainer._auxiliary_weight(
        model,
        (decision_video, decision_text, decision_targets),
        (action_video, action_targets, action_mask),
        arm,
    )

    assert np.isfinite(weight) and weight > 0
    assert -1 <= diagnostics["initial_gradient_cosine"] <= 1
    assert diagnostics["validation_used_for_weight"] is False
