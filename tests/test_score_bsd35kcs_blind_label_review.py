from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from scripts.pretrained_reuse import score_bsd35kcs_blind_label_review as scoring


def _inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path, Path, list[dict[str, str]]]:
    rows = [
        {
            "blind_id": f"clip-{index:02d}",
            "sound_id": f"sound-{index:02d}",
            "source_class": f"class-{index:02d}",
        }
        for index in range(23)
    ]
    key_path = tmp_path / "restricted-key.json"
    key_path.write_text(
        json.dumps(
            {
                "status": "RESTRICTED_KEY_KEEP_SEPARATE_FROM_REVIEWERS",
                "rows": rows,
            }
        ),
        encoding="utf-8",
    )
    ids_hash = hashlib.sha256(
        ("\n".join(row["sound_id"] for row in rows) + "\n").encode()
    ).hexdigest()
    reviewer_paths = [tmp_path / "reviewer-1.csv", tmp_path / "reviewer-2.csv"]
    for reviewer_index, path in enumerate(reviewer_paths):
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=[
                    "blind_id",
                    "audio_file",
                    "judgment",
                    "confidence_1_to_5",
                    "ambiguous_reason",
                    "notes",
                ],
            )
            writer.writeheader()
            for index, row in enumerate(rows):
                judgment = row["source_class"]
                reason = ""
                if reviewer_index == 1 and index == 0:
                    judgment = "class-01"
                if reviewer_index == 0 and index == 1:
                    judgment = scoring.AMBIGUOUS
                    reason = "unclear clip"
                writer.writerow(
                    {
                        "blind_id": row["blind_id"],
                        "audio_file": f"audio/{row['blind_id']}.wav",
                        "judgment": judgment,
                        "confidence_1_to_5": "4",
                        "ambiguous_reason": reason,
                        "notes": "",
                    }
                )
    monkeypatch.setattr(scoring, "SAMPLE_COUNT", 23)
    monkeypatch.setattr(scoring, "SAMPLE_ID_ORDER_SHA256", ids_hash)
    return key_path, reviewer_paths[0], reviewer_paths[1], rows


def test_scores_publisher_label_agreement_and_interrater_without_claiming_truth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key, first, second, _rows = _inputs(tmp_path, monkeypatch)

    report = scoring.score_reviews(
        key_path=key, reviewer_one_path=first, reviewer_two_path=second
    )

    assert report["status"] == "BLIND_REVIEW_SCORED_ADJUDICATION_REQUIRED"
    assert report["sample_count"] == 23
    assert report["reviewer_one"]["ambiguous_n"] == 1
    assert report["reviewer_one"]["publisher_label_agreement_rate_all"] == pytest.approx(22 / 23)
    assert report["interrater"]["raw_agreement_rate"] == pytest.approx(21 / 23)
    assert report["items_requiring_adjudication"] == ["clip-00", "clip-01"]
    assert report["corpus_fit_admission"] is False
    assert "not model accuracy" in report["interpretation"]


def test_reports_explicit_duration_attrition_without_scoring_missing_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key, first, second, rows = _inputs(tmp_path, monkeypatch)
    payload = json.loads(key.read_text(encoding="utf-8"))
    excluded_blind_id = rows[0]["blind_id"]
    excluded_row = next(row for row in payload["rows"] if row["blind_id"] == excluded_blind_id)
    excluded_row["review_status"] = "excluded_duration"
    excluded_row["exclusion_reason"] = "duration_exceeds_30_seconds"
    del excluded_row["blind_id"]
    key.write_text(json.dumps(payload), encoding="utf-8")
    for sheet in (first, second):
        with sheet.open(newline="", encoding="utf-8") as stream:
            sheet_rows = [
                row for row in csv.DictReader(stream) if row["blind_id"] != excluded_blind_id
            ]
            fieldnames = [
                "blind_id",
                "audio_file",
                "judgment",
                "confidence_1_to_5",
                "ambiguous_reason",
                "notes",
            ]
        with sheet.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(sheet_rows)

    report = scoring.score_reviews(
        key_path=key, reviewer_one_path=first, reviewer_two_path=second
    )

    assert report["sample_count"] == 23
    assert report["reviewable_sample_count"] == 22
    assert report["duration_excluded_count"] == 1
    assert report["duration_exclusion_reason_counts"] == {"duration_exceeds_30_seconds": 1}
    assert report["reviewer_one"]["n"] == 22


def test_missing_response_row_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key, first, second, _rows = _inputs(tmp_path, monkeypatch)
    lines = first.read_text(encoding="utf-8").splitlines()
    first.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="incomplete"):
        scoring.score_reviews(key_path=key, reviewer_one_path=first, reviewer_two_path=second)


def test_invalid_or_unexplained_ambiguous_response_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key, first, second, _rows = _inputs(tmp_path, monkeypatch)
    with first.open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    records[0]["judgment"] = scoring.AMBIGUOUS
    records[0]["ambiguous_reason"] = ""
    with first.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)

    with pytest.raises(ValueError, match="must explain"):
        scoring.score_reviews(key_path=key, reviewer_one_path=first, reviewer_two_path=second)


def test_unknown_blind_id_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key, first, second, _rows = _inputs(tmp_path, monkeypatch)
    with first.open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    records[0]["blind_id"] = "unknown"
    with first.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)

    with pytest.raises(ValueError, match="unknown blind ID"):
        scoring.score_reviews(key_path=key, reviewer_one_path=first, reviewer_two_path=second)
