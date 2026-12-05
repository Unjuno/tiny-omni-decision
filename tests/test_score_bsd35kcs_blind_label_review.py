from __future__ import annotations

import csv
import hashlib
import json
import wave
from pathlib import Path

import pytest

from scripts.pretrained_reuse import score_bsd35kcs_blind_label_review as scoring


def _inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path, Path, Path, list[dict[str, str]]]:
    package = tmp_path / "review-package"
    audio_dir = package / "audio"
    audio_dir.mkdir(parents=True)
    source_media_manifest_sha256 = "a" * 64
    rows = [
        {
            "blind_id": f"clip-{index:02d}",
            "sound_id": f"sound-{index:02d}",
            "source_class": f"class-{index:02d}",
            "review_status": "reviewable",
            "file_sha256": hashlib.sha256(f"wav-{index}".encode()).hexdigest(),
        }
        for index in range(23)
    ]
    for index, row in enumerate(rows):
        (audio_dir / f"{row['blind_id']}.wav").write_bytes(f"wav-{index}".encode())
    key_path = tmp_path / "restricted-key.json"
    key_path.write_text(
        json.dumps(
            {
                "status": "RESTRICTED_KEY_KEEP_SEPARATE_FROM_REVIEWERS",
                "source_media_manifest_sha256": source_media_manifest_sha256,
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
    instructions = b"Pinned independent audio-only taxonomy review instructions."
    (package / "instructions.txt").write_bytes(instructions)

    def write_package_manifest(key_payload: dict[str, object]) -> None:
        reviewable = [
            row for row in key_payload["rows"] if row.get("review_status") == "reviewable"
        ]
        manifest = {
            "status": "BLINDED_REVIEW_PACKAGE_NOT_YET_REVIEWED",
            "reviewed_examples_reserved_from_fitting": True,
            "sealed_evaluation_accessed": False,
            "source_labels_or_ids_included": False,
            "source_media_manifest_sha256": source_media_manifest_sha256,
            "sample_id_order_sha256": ids_hash,
            "sample_count": 23,
            "reviewable_count": len(reviewable),
            "duration_excluded_count": 23 - len(reviewable),
            "audio_sha256_set": hashlib.sha256(
                "\n".join(sorted(row["file_sha256"] for row in reviewable)).encode()
            ).hexdigest(),
            "reviewer_order_sha256": {
                str(index + 1): hashlib.sha256(
                    "\n".join(row["blind_id"] for row in rows).encode()
                ).hexdigest()
                for index in range(2)
            },
        }
        (package / "package-manifest.json").write_text(
            json.dumps(manifest, sort_keys=True), encoding="utf-8"
        )

    key_payload = json.loads(key_path.read_text(encoding="utf-8"))
    write_package_manifest(key_payload)
    monkeypatch.setattr(scoring, "SAMPLE_COUNT", 23)
    monkeypatch.setattr(scoring, "SAMPLE_ID_ORDER_SHA256", ids_hash)
    monkeypatch.setattr(
        scoring, "EXPECTED_RESTRICTED_KEY_SHA256", scoring._sha256(key_path.read_bytes())
    )
    monkeypatch.setattr(
        scoring,
        "EXPECTED_REVIEW_PACKAGE_MANIFEST_SHA256",
        scoring._sha256((package / "package-manifest.json").read_bytes()),
    )
    monkeypatch.setattr(
        scoring, "EXPECTED_REVIEW_INSTRUCTIONS_SHA256", scoring._sha256(instructions)
    )
    return key_path, package, reviewer_paths[0], reviewer_paths[1], rows


def test_scores_publisher_label_agreement_and_interrater_without_claiming_truth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key, package, first, second, _rows = _inputs(tmp_path, monkeypatch)

    report = scoring.score_reviews(
        key_path=key,
        review_package_dir=package,
        reviewer_one_path=first,
        reviewer_two_path=second,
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
    key, package, first, second, rows = _inputs(tmp_path, monkeypatch)
    payload = json.loads(key.read_text(encoding="utf-8"))
    excluded_blind_id = rows[0]["blind_id"]
    excluded_row = next(row for row in payload["rows"] if row["blind_id"] == excluded_blind_id)
    excluded_row["review_status"] = "excluded_duration"
    excluded_row["exclusion_reason"] = "duration_exceeds_30_seconds"
    del excluded_row["blind_id"]
    (package / "audio" / f"{excluded_blind_id}.wav").unlink()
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

    key.write_text(json.dumps(payload), encoding="utf-8")
    key_sha256 = scoring._sha256(key.read_bytes())
    monkeypatch.setattr(scoring, "EXPECTED_RESTRICTED_KEY_SHA256", key_sha256)
    package_manifest_path = package / "package-manifest.json"
    package_manifest = json.loads(package_manifest_path.read_text(encoding="utf-8"))
    reviewable = [row for row in payload["rows"] if row.get("review_status") == "reviewable"]
    package_manifest["reviewable_count"] = len(reviewable)
    package_manifest["duration_excluded_count"] = 1
    package_manifest["audio_sha256_set"] = hashlib.sha256(
        "\n".join(sorted(row["file_sha256"] for row in reviewable)).encode()
    ).hexdigest()
    order_hash = hashlib.sha256(
        "\n".join(row["blind_id"] for row in reviewable).encode()
    ).hexdigest()
    package_manifest["reviewer_order_sha256"] = {"1": order_hash, "2": order_hash}
    package_manifest_path.write_text(json.dumps(package_manifest, sort_keys=True), encoding="utf-8")
    monkeypatch.setattr(
        scoring,
        "EXPECTED_REVIEW_PACKAGE_MANIFEST_SHA256",
        scoring._sha256(package_manifest_path.read_bytes()),
    )

    report = scoring.score_reviews(
        key_path=key,
        review_package_dir=package,
        reviewer_one_path=first,
        reviewer_two_path=second,
    )

    assert report["sample_count"] == 23
    assert report["reviewable_sample_count"] == 22
    assert report["duration_excluded_count"] == 1
    assert report["duration_exclusion_reason_counts"] == {"duration_exceeds_30_seconds": 1}
    assert report["reviewer_one"]["n"] == 22


def test_missing_response_row_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    key, package, first, second, _rows = _inputs(tmp_path, monkeypatch)
    lines = first.read_text(encoding="utf-8").splitlines()
    first.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="incomplete"):
        scoring.score_reviews(
            key_path=key,
            review_package_dir=package,
            reviewer_one_path=first,
            reviewer_two_path=second,
        )


def test_incomplete_review_is_rejected_before_restricted_key_is_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _key, package, first, second, _rows = _inputs(tmp_path, monkeypatch)
    with first.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
        fields = list(rows[0])
    rows[0]["judgment"] = ""
    with first.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    missing_key = tmp_path / "restricted-key-must-not-be-read.json"
    with pytest.raises(ValueError, match="restricted key was not opened"):
        scoring.score_reviews(
            key_path=missing_key,
            review_package_dir=package,
            reviewer_one_path=first,
            reviewer_two_path=second,
        )
    assert not missing_key.exists()


def test_invalid_or_unexplained_ambiguous_response_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key, package, first, second, _rows = _inputs(tmp_path, monkeypatch)
    with first.open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    records[0]["judgment"] = scoring.AMBIGUOUS
    records[0]["ambiguous_reason"] = ""
    with first.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)

    with pytest.raises(ValueError, match="must explain"):
        scoring.score_reviews(
            key_path=key,
            review_package_dir=package,
            reviewer_one_path=first,
            reviewer_two_path=second,
        )


def test_unknown_blind_id_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    key, package, first, second, _rows = _inputs(tmp_path, monkeypatch)
    with first.open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    records[0]["blind_id"] = "unknown"
    with first.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)

    with pytest.raises(ValueError, match="unknown blind ID"):
        scoring.score_reviews(
            key_path=key,
            review_package_dir=package,
            reviewer_one_path=first,
            reviewer_two_path=second,
        )


def test_changed_review_audio_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    key, package, first, second, rows = _inputs(tmp_path, monkeypatch)
    audio_path = package / "audio" / f"{rows[0]['blind_id']}.wav"
    audio_path.write_bytes(b"changed audio")

    with pytest.raises(ValueError, match="differs from the restricted key"):
        scoring.score_reviews(
            key_path=key,
            review_package_dir=package,
            reviewer_one_path=first,
            reviewer_two_path=second,
        )


def _sanitized_package_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    source_media_manifest_sha256 = "b" * 64
    instructions = b"Pinned independent audio-only taxonomy review instructions."
    ids = [f"clip-{index:016x}" for index in range(23)]
    orders = {"1": ids, "2": list(reversed(ids))}
    order_hashes = {
        reviewer: hashlib.sha256("\n".join(order).encode()).hexdigest()
        for reviewer, order in orders.items()
    }
    original_dir = tmp_path / "original-package"
    sanitized_dir = tmp_path / "sanitized-package"
    for package in (original_dir, sanitized_dir):
        (package / "audio").mkdir(parents=True)
        (package / "instructions.txt").write_bytes(instructions)
    key_rows = []
    sanitized_hashes = []
    for index, blind_id in enumerate(ids):
        original_path = original_dir / "audio" / f"{blind_id}.wav"
        with wave.open(str(original_path), "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(8000)
            output.writeframes((index + 10).to_bytes(2, "little") * 16)
        clean_bytes = original_path.read_bytes()
        list_chunk = b"LIST" + (8).to_bytes(4, "little") + b"INFOINAM"
        original_bytes = clean_bytes + list_chunk
        original_bytes = (
            original_bytes[:4]
            + (len(original_bytes) - 8).to_bytes(4, "little")
            + original_bytes[8:]
        )
        original_path.write_bytes(original_bytes)
        sanitized_path = sanitized_dir / "audio" / f"{blind_id}.wav"
        sanitized_path.write_bytes(clean_bytes)
        key_rows.append(
            {
                "blind_id": blind_id,
                "sound_id": f"sound-{index:02d}",
                "source_class": f"class-{index:02d}",
                "review_status": "reviewable",
                "file_sha256": hashlib.sha256(original_bytes).hexdigest(),
            }
        )
        sanitized_hashes.append(hashlib.sha256(clean_bytes).hexdigest())

    id_hash = hashlib.sha256(
        ("\n".join(row["sound_id"] for row in key_rows) + "\n").encode()
    ).hexdigest()
    common_manifest = {
        "status": "BLINDED_REVIEW_PACKAGE_NOT_YET_REVIEWED",
        "reviewed_examples_reserved_from_fitting": True,
        "sealed_evaluation_accessed": False,
        "source_labels_or_ids_included": False,
        "source_media_manifest_sha256": source_media_manifest_sha256,
        "sample_id_order_sha256": id_hash,
        "sample_count": 23,
        "reviewable_count": 23,
        "duration_excluded_count": 0,
        "reviewer_order_sha256": order_hashes,
    }
    original_manifest = {
        **common_manifest,
        "audio_sha256_set": hashlib.sha256(
            "\n".join(sorted(row["file_sha256"] for row in key_rows)).encode()
        ).hexdigest(),
    }
    original_bytes = json.dumps(original_manifest, sort_keys=True).encode()
    sanitized_manifest = {
        **common_manifest,
        "schema_version": 2,
        "study_id": "bsd35kcs-blind-label-review-v1-metadata-stripped-v2",
        "source_package_manifest_sha256": scoring._sha256(original_bytes),
        "audio_metadata_policy": scoring.EXPECTED_SANITIZED_AUDIO_POLICY,
        "audio_sha256_set": hashlib.sha256(
            "\n".join(sorted(sanitized_hashes)).encode()
        ).hexdigest(),
    }
    sanitized_bytes = json.dumps(sanitized_manifest, sort_keys=True).encode()
    (original_dir / "package-manifest.json").write_bytes(original_bytes)
    (sanitized_dir / "package-manifest.json").write_bytes(sanitized_bytes)
    monkeypatch.setattr(scoring, "SAMPLE_COUNT", 23)
    monkeypatch.setattr(scoring, "SAMPLE_ID_ORDER_SHA256", id_hash)
    monkeypatch.setattr(
        scoring, "EXPECTED_REVIEW_PACKAGE_MANIFEST_SHA256", scoring._sha256(original_bytes)
    )
    monkeypatch.setattr(
        scoring,
        "EXPECTED_SANITIZED_REVIEW_PACKAGE_MANIFEST_SHA256",
        scoring._sha256(sanitized_bytes),
    )
    monkeypatch.setattr(
        scoring,
        "EXPECTED_SANITIZED_REVIEW_AUDIO_SHA256_SET",
        sanitized_manifest["audio_sha256_set"],
    )
    monkeypatch.setattr(
        scoring, "EXPECTED_REVIEW_INSTRUCTIONS_SHA256", scoring._sha256(instructions)
    )
    key = tmp_path / "restricted-key.json"
    key_bytes = json.dumps(
        {
            "status": "RESTRICTED_KEY_KEEP_SEPARATE_FROM_REVIEWERS",
            "source_media_manifest_sha256": source_media_manifest_sha256,
            "rows": key_rows,
        }
    ).encode()
    key.write_bytes(key_bytes)
    monkeypatch.setattr(scoring, "EXPECTED_RESTRICTED_KEY_SHA256", scoring._sha256(key_bytes))

    reviewer_paths = [tmp_path / "reviewer-1.csv", tmp_path / "reviewer-2.csv"]
    for reviewer_index, path in enumerate(reviewer_paths):
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=sorted(scoring.REQUIRED_RESPONSE_FIELDS))
            writer.writeheader()
            for blind_id in orders[str(reviewer_index + 1)]:
                writer.writerow(
                    {
                        "blind_id": blind_id,
                        "audio_file": f"audio/{blind_id}.wav",
                        "judgment": f"class-{int(blind_id[-2:], 16):02d}",
                        "confidence_1_to_5": "4",
                        "ambiguous_reason": "",
                        "notes": "",
                    }
                )
    return key, original_dir, sanitized_dir, reviewer_paths


def test_scores_sanitized_package_only_after_pcm_matches_pinned_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key, original, sanitized, reviewers = _sanitized_package_inputs(tmp_path, monkeypatch)

    with pytest.raises(ValueError, match="requires the pinned original reference"):
        scoring.score_reviews(
            key_path=key,
            review_package_dir=sanitized,
            reviewer_one_path=reviewers[0],
            reviewer_two_path=reviewers[1],
        )

    report = scoring.score_reviews(
        key_path=key,
        review_package_dir=sanitized,
        reviewer_one_path=reviewers[0],
        reviewer_two_path=reviewers[1],
        reference_package_dir=original,
    )

    assert report["sanitized_audio_pcm_match_verified"] is True
    assert (
        report["review_package_audio_sha256_set"]
        == scoring.EXPECTED_SANITIZED_REVIEW_AUDIO_SHA256_SET
    )
    assert report["corpus_fit_admission"] is False


def test_rejects_sanitized_audio_with_changed_pcm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key, original, sanitized, reviewers = _sanitized_package_inputs(tmp_path, monkeypatch)
    audio = next((sanitized / "audio").glob("*.wav"))
    with wave.open(str(audio), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(8000)
        output.writeframes(b"\x00\x00" * 16)

    with pytest.raises(ValueError, match="sanitized review WAV differs"):
        scoring.score_reviews(
            key_path=key,
            review_package_dir=sanitized,
            reviewer_one_path=reviewers[0],
            reviewer_two_path=reviewers[1],
            reference_package_dir=original,
        )


def test_reordered_reviewer_rows_are_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key, package, first, second, _rows = _inputs(tmp_path, monkeypatch)
    with first.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        records = list(reader)
    records[0], records[1] = records[1], records[0]
    with first.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

    with pytest.raises(ValueError, match="row order differs"):
        scoring.score_reviews(
            key_path=key,
            review_package_dir=package,
            reviewer_one_path=first,
            reviewer_two_path=second,
        )
