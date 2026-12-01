import json
from pathlib import Path

import pytest

from scripts.pretrained_reuse.audit_mavd_parent_coverage import summarize_predictions


def _row(clip_id: str, candidate: str, target: int, condition: str = "joint_single") -> dict:
    return {
        "candidate": candidate,
        "clip_id": clip_id,
        "condition": condition,
        "group_id": "site-a",
        "prediction": 0,
        "probability_yes": 0.4,
        "sample_id": f"{clip_id}::{candidate}",
        "target": target,
    }


def test_counts_positive_recording_groups_and_ignores_predictions(tmp_path: Path) -> None:
    path = tmp_path / "predictions.jsonl"
    rows = [
        _row("recording_00_0", "car", 1),
        _row("recording_00_0", "truck", 0),
        _row("recording_00_1", "car", 0),
        _row("recording_00_1", "truck", 0),
        _row("recording_01_0", "car", 1),
        _row("recording_01_0", "truck", 1),
        _row("recording_01_0", "car", 1, "video_only"),
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")

    result = summarize_predictions(path)

    assert result["decision_rows"] == 6
    assert result["unique_clips"] == 3
    assert result["unique_parent_recordings"] == 2
    assert result["candidate_summary"]["car"]["positive_clips"] == 2
    assert result["candidate_summary"]["car"]["positive_parent_recordings"] == 2
    assert result["candidate_summary"]["truck"]["positive_parent_recordings"] == 1
    assert result["site_summary"]["site-a"]["candidates"]["truck"]["positive_clips"] == 1


def test_rejects_incomplete_candidate_rows(tmp_path: Path) -> None:
    path = tmp_path / "predictions.jsonl"
    rows = [
        _row("recording_00_0", "car", 1),
        _row("recording_00_0", "truck", 0),
        _row("recording_00_1", "car", 1),
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="Incomplete candidate set"):
        summarize_predictions(path)
