from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

from scripts.pretrained_reuse import audit_avmit_annotations as audit


def _rows() -> list[dict[str, str]]:
    return [
        {
            "asset_id_sha256": "a" * 64,
            "feature_record": "barking/yt-yFToPGxsSgw_5.tfrecord",
            "split": "train",
            "target_label": "barking",
        },
        {
            "asset_id_sha256": "b" * 64,
            "feature_record": "sneezing/yt-yFToPGxsSgw_8.tfrecord",
            "split": "train",
            "target_label": "sneezing",
        },
        {
            "asset_id_sha256": "c" * 64,
            "feature_record": "barking/abcdefghijk_3.tfrecord",
            "split": "train",
            "target_label": "barking",
        },
    ]


def _raw(rows: list[dict[str, str]] | None = None) -> bytes:
    records = _rows() if rows is None else rows
    return b"".join(
        json.dumps(record, sort_keys=True, separators=(",", ":")).encode() + b"\n"
        for record in records
    )


def _pin_fixture(monkeypatch: pytest.MonkeyPatch, raw: bytes) -> None:
    monkeypatch.setattr(audit, "APPROVED_TRAIN_BYTES", len(raw))
    monkeypatch.setattr(audit, "APPROVED_TRAIN_SHA256", hashlib.sha256(raw).hexdigest())
    monkeypatch.setattr(audit, "APPROVED_TRAIN_ROWS", len(raw.splitlines()))


def test_pinned_train_metadata_reports_source_groups_and_label_counts(monkeypatch):
    raw = _raw()
    _pin_fixture(monkeypatch, raw)

    result = audit.audit_train_bytes(raw)

    assert result["source_artifact"]["rows"] == 3
    assert result["data_quality"]["unique_feature_records"] == 3
    assert result["data_quality"]["parsed_source_video_id_groups"] == 1
    assert result["data_quality"]["records_with_parsed_source_video_id"] == 2
    assert result["data_quality"]["records_without_parsed_source_video_id"] == 1
    assert result["data_quality"]["source_video_groups_with_multiple_records"] == 1
    assert result["data_quality"]["source_video_groups_with_multiple_target_labels"] == 1
    assert result["data_quality"]["target_label_counts"] == {"barking": 2, "sneezing": 1}
    assert "unavailable" in result["data_quality"]["vote_counts_or_rater_agreement"]
    assert result["fit_admission_status"] == "NOT_ADMITTED"
    assert result["isolation"]["prior_sealed_ids_or_labels_opened"] is False


def test_wrong_artifact_hash_is_rejected_before_json_decoding(monkeypatch):
    raw = b"this is deliberately not JSON\n"
    monkeypatch.setattr(audit, "APPROVED_TRAIN_BYTES", len(raw))
    monkeypatch.setattr(audit, "APPROVED_TRAIN_SHA256", "0" * 64)
    monkeypatch.setattr(audit.json, "loads", lambda *_args, **_kwargs: pytest.fail("decoded"))

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        audit.audit_train_bytes(raw)


def test_wrong_byte_count_is_rejected_before_hash_or_json(monkeypatch):
    raw = b"{}\n"
    monkeypatch.setattr(audit, "APPROVED_TRAIN_BYTES", len(raw) + 1)
    monkeypatch.setattr(audit.json, "loads", lambda *_args, **_kwargs: pytest.fail("decoded"))

    with pytest.raises(ValueError, match="byte count mismatch"):
        audit.audit_train_bytes(raw)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda row: row.update(split="validation"), "non-TRAIN"),
        (lambda row: row.update(asset_id_sha256="bad"), "invalid asset hash"),
        (lambda row: row.update(feature_record="../sealed/file.tfrecord"), "unsafe feature"),
        (lambda row: row.update(target_label=""), "missing target label"),
    ],
)
def test_invalid_train_records_fail_closed(monkeypatch, mutate, message):
    rows = _rows()
    mutate(rows[0])
    raw = _raw(rows)
    _pin_fixture(monkeypatch, raw)

    with pytest.raises(ValueError, match=message):
        audit.audit_train_bytes(raw)


def test_duplicate_feature_records_fail_closed(monkeypatch):
    rows = _rows()
    rows[1]["feature_record"] = rows[0]["feature_record"]
    raw = _raw(rows)
    _pin_fixture(monkeypatch, raw)

    with pytest.raises(ValueError, match="duplicate feature_record"):
        audit.audit_train_bytes(raw)


def test_only_fixed_train_artifact_path_can_be_opened(monkeypatch, tmp_path: Path):
    opened: list[Path] = []
    monkeypatch.setattr(Path, "read_bytes", lambda path: opened.append(path) or b"")

    with pytest.raises(ValueError, match="fixed non-sealed TRAIN"):
        audit.audit_approved_train(tmp_path / "sealed.jsonl")

    assert opened == []


def test_legacy_mixed_csv_cli_is_rejected_before_any_input_is_opened(
    monkeypatch, tmp_path: Path
):
    opened: list[Path] = []

    def forbidden_open(path: Path, *args, **kwargs):
        opened.append(path)
        raise AssertionError("legacy CSV path must not be opened")

    monkeypatch.setattr(Path, "open", forbidden_open)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "audit_avmit_annotations",
            "--ratings",
            str(tmp_path / "ratings.csv"),
            "--test-manifest",
            str(tmp_path / "test.csv"),
            "--output",
            str(tmp_path / "out.json"),
        ],
    )

    with pytest.raises(SystemExit):
        audit.main()

    assert opened == []
