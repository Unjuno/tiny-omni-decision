from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.pretrained_reuse.evaluate_mavd_audio_video_probability_ensemble import (
    evaluate_ensemble,
)


def _row(condition: str, *, target: int = 1, probability: float = 0.8) -> dict:
    return {
        "candidate": "car",
        "clip_id": "recording_00_0",
        "condition": condition,
        "group_id": "site-a",
        "probability_yes": probability,
        "sample_id": "recording_00_0::car",
        "target": target,
    }


def _write(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")


def test_fixed_probability_mean_ensemble_is_paired_and_deterministic(tmp_path: Path) -> None:
    source = tmp_path / "predictions.jsonl"
    _write(
        source,
        [
            _row("audio_only", probability=0.9),
            _row("video_only", probability=0.3),
            _row("joint_single", probability=0.99),
        ],
    )

    summary, rows = evaluate_ensemble(source)

    assert summary["metrics"]["count"] == 1
    assert rows[0]["probability_yes"] == pytest.approx(0.6)
    assert rows[0]["condition"] == "audio_video_probability_mean_50_50"


@pytest.mark.parametrize(
    "right_row, message",
    [
        (None, "Missing paired model prediction"),
        (_row("video_only", target=0), "Target or held-out group mismatch"),
        (
            _row("video_only", probability=0.3) | {"group_id": "other"},
            "Target or held-out group mismatch",
        ),
    ],
)
def test_rejects_unpaired_or_inconsistent_predictions(
    tmp_path: Path, right_row: dict | None, message: str
) -> None:
    source = tmp_path / "predictions.jsonl"
    rows = [_row("audio_only", probability=0.9)]
    if right_row is not None:
        rows.append(right_row)
    _write(source, rows)

    with pytest.raises(ValueError, match=message):
        evaluate_ensemble(source)


def test_rejects_duplicate_predictions(tmp_path: Path) -> None:
    source = tmp_path / "predictions.jsonl"
    _write(source, [_row("audio_only"), _row("audio_only"), _row("video_only")])

    with pytest.raises(ValueError, match="Duplicate audio_only row"):
        evaluate_ensemble(source)
