import json
from pathlib import Path

import pytest

from scripts.pretrained_reuse.audit_mavd_joint_aux_probability_coherence import (
    audit_probability_coherence,
)


def _row(
    sample_id: str, *, audio: float, video: float, joint: float, condition: str = "joint_aux"
) -> dict:
    return {
        "sample_id": sample_id,
        "clip_id": "source_00_0",
        "candidate": "car",
        "group_id": "site-a",
        "condition": condition,
        "audio_probability": audio,
        "video_probability": video,
        "probability_yes": joint,
        # Deliberately present: this diagnostic must not depend on target values.
        "target": 0,
        "audio_target": 1,
        "video_target": 1,
    }


def _write_rows(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")


def test_checks_frechet_bounds_without_using_targets(tmp_path: Path) -> None:
    path = tmp_path / "predictions.jsonl"
    _write_rows(
        path,
        [
            _row("ok", audio=0.8, video=0.7, joint=0.6),
            _row("too-low", audio=0.8, video=0.7, joint=0.3),
            _row("too-high", audio=0.4, video=0.7, joint=0.43),
            _row("other-condition", audio=0.0, video=0.0, joint=0.0, condition="joint_single"),
        ],
    )

    result = audit_probability_coherence(path)

    assert result["truth_labels_read"] is False
    assert result["predictions_recomputed"] is False
    assert result["overall"] == {
        "rows": 3,
        "outside_bounds_gt_1e-6": 2,
        "outside_bounds_gt_0_05": 1,
        "below_lower_bound": 1,
        "above_upper_bound": 1,
        "mean_absolute_violation": pytest.approx(0.0766666667),
        "maximum_absolute_violation": pytest.approx(0.2),
    }


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.1, 1.1, "0.5"])
def test_rejects_invalid_probabilities(tmp_path: Path, bad: object) -> None:
    path = tmp_path / "predictions.jsonl"
    _write_rows(path, [_row("bad", audio=bad, video=0.5, joint=0.4)])
    with pytest.raises(ValueError, match="audio_probability"):
        audit_probability_coherence(path)


def test_rejects_duplicate_samples(tmp_path: Path) -> None:
    path = tmp_path / "predictions.jsonl"
    row = _row("duplicate", audio=0.8, video=0.7, joint=0.6)
    _write_rows(path, [row, row])
    with pytest.raises(ValueError, match="Duplicate joint_aux sample_id"):
        audit_probability_coherence(path)
