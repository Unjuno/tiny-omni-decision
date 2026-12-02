from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from scripts.pretrained_reuse.audit_holoassist_trainval_quality import summarize_trainval


def _make_inputs(root: Path) -> tuple[Path, Path]:
    split_path = root / "splits.zip"
    with zipfile.ZipFile(split_path, "w") as archive:
        archive.writestr("train-v1_2.txt", "train-1\n")
        archive.writestr("val-v1_2.txt", "val-1\n")
        archive.writestr("test-v1_2.txt", "test-1\n")
    annotations = [
        {
            "video_name": "train-1",
            "taskType": "Toy",
            "videoMetadata": {"duration": 5.0},
            "events": [
                {
                    "label": "Fine grained action",
                    "start": 1.0,
                    "end": 2.0,
                    "attributes": {
                        "Action Correctness": "Correct Action",
                        "private_text": "must never appear in aggregate",
                    },
                }
            ],
        },
        {
            "video_name": "val-1",
            "taskType": "Toy",
            "videoMetadata": {"duration": 3.0},
            "events": [
                {
                    "label": "Conversation",
                    "start": 1.0,
                    "end": 4.0,
                    "attributes": {
                        "Conversation Purpose": "Instructor-start-conversation: Other",
                        "Transcription": "private transcript must not appear",
                        "Transcription Confidence": "high-confidence-transcription",
                    },
                }
            ],
        },
    ]
    annotation_path = root / "trainval.json"
    annotation_path.write_text(json.dumps(annotations), encoding="utf-8")
    return split_path, annotation_path


def test_aggregates_only_train_and_validation_and_never_emits_transcript(tmp_path: Path) -> None:
    split_path, annotation_path = _make_inputs(tmp_path)
    result = summarize_trainval(split_path, annotation_path)
    serialized = json.dumps(result)
    assert result["rows_by_split"] == {"train": 1, "validation": 1}
    assert result["annotation_test_id_matches"] == 0
    assert result["unassigned_trainval_rows"] == 0
    assert result["action_correctness_counts"]["train"] == {"correct action": 1}
    assert result["event_timing"]["validation"]["past_video_duration_over_50ms"] == 1
    assert "private transcript" not in serialized
    assert "must never appear" not in serialized


def test_rejects_test_annotation_or_duplicate_id(tmp_path: Path) -> None:
    split_path, annotation_path = _make_inputs(tmp_path)
    rows = json.loads(annotation_path.read_text(encoding="utf-8"))
    rows[0]["video_name"] = "test-1"
    annotation_path.write_text(json.dumps(rows), encoding="utf-8")
    with pytest.raises(ValueError, match="official test IDs"):
        summarize_trainval(split_path, annotation_path)

    rows[0]["video_name"] = "train-1"
    rows.append(rows[0])
    annotation_path.write_text(json.dumps(rows), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate annotation"):
        summarize_trainval(split_path, annotation_path)


def test_rejects_overlapping_split_ids(tmp_path: Path) -> None:
    split_path, annotation_path = _make_inputs(tmp_path)
    with zipfile.ZipFile(split_path, "w") as archive:
        archive.writestr("train-v1_2.txt", "shared\n")
        archive.writestr("val-v1_2.txt", "shared\n")
        archive.writestr("test-v1_2.txt", "test-1\n")
    with pytest.raises(ValueError, match="overlap"):
        summarize_trainval(split_path, annotation_path)


def test_rejects_duplicate_id_within_official_split(tmp_path: Path) -> None:
    split_path, annotation_path = _make_inputs(tmp_path)
    with zipfile.ZipFile(split_path, "w") as archive:
        archive.writestr("train-v1_2.txt", "train-1\ntrain-1\n")
        archive.writestr("val-v1_2.txt", "val-1\n")
        archive.writestr("test-v1_2.txt", "test-1\n")
    with pytest.raises(ValueError, match="duplicate IDs"):
        summarize_trainval(split_path, annotation_path)


def test_preserves_spaces_inside_official_session_id(tmp_path: Path) -> None:
    split_path, annotation_path = _make_inputs(tmp_path)
    with zipfile.ZipFile(split_path, "w") as archive:
        archive.writestr("train-v1_2.txt", "train session-1\n")
        archive.writestr("val-v1_2.txt", "val-1\n")
        archive.writestr("test-v1_2.txt", "test-1\n")
    rows = json.loads(annotation_path.read_text(encoding="utf-8"))
    rows[0]["video_name"] = "train session-1"
    annotation_path.write_text(json.dumps(rows), encoding="utf-8")

    result = summarize_trainval(split_path, annotation_path)

    assert result["split_ids"]["train"] == 1
    assert result["rows_by_split"] == {"train": 1, "validation": 1}
    assert result["unassigned_trainval_rows"] == 0
