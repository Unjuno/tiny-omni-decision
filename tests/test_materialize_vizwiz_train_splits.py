from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from scripts.materialize_vizwiz_train_splits import materialize_splits
from tests.test_audit_vizwiz_train_annotations import _fixture_rows


def _identity_manifest(rows: list[dict], source_sha256: str) -> dict:
    image_hashes = {
        row["image"]: f"{index:064x}" for index, row in enumerate(rows, start=1)
    }
    image_hashes[rows[1]["image"]] = image_hashes[rows[0]["image"]]
    return {
        "schema_version": 1,
        "archive_sha256": "a" * 64,
        "annotation_train_json_sha256": source_sha256,
        "identity_kind": "exact JPEG file-byte SHA-256",
        "image_id_to_sha256": image_hashes,
    }


def test_materializes_all_train_rows_with_media_grouped_validation(tmp_path) -> None:
    rows = _fixture_rows()
    source_sha256 = "e" * 64
    identity = _identity_manifest(rows, source_sha256)
    output_dir = tmp_path / "materialized"

    manifest = materialize_splits(
        rows,
        source_train_json_sha256=source_sha256,
        identity_manifest=identity,
        identity_manifest_sha256="f" * 64,
        output_dir=output_dir,
    )

    train = [json.loads(line) for line in (output_dir / "train.jsonl").read_text().splitlines()]
    validation = [
        json.loads(line) for line in (output_dir / "validation.jsonl").read_text().splitlines()
    ]
    assert len(train) + len(validation) == len(rows)
    assert manifest["publisher_train_records_used_exactly_once"] is True
    assert manifest["publisher_validation_or_test_annotations_loaded"] is False
    assert manifest["publisher_test_annotations_used"] is False
    assert set(manifest["splits"]) == {"train", "validation"}
    assert manifest["split_integrity"]["media_identity_overlap"] == 0
    assert {row["image"] for row in train}.isdisjoint({row["image"] for row in validation})
    combined = {row["image"]: "train" for row in train}
    combined.update({row["image"]: "validation" for row in validation})
    assert combined[rows[0]["image"]] == combined[rows[1]["image"]]
    for filename, file_info in manifest["files"].items():
        payload = (output_dir / filename).read_bytes()
        assert len(payload) == file_info["bytes"]
        assert hashlib.sha256(payload).hexdigest() == file_info["sha256"]


def test_materializer_refuses_existing_output_directory(tmp_path) -> None:
    rows = _fixture_rows()
    source_sha256 = "e" * 64
    output_dir = tmp_path / "materialized"
    output_dir.mkdir()
    with pytest.raises(FileExistsError, match="fresh attempt"):
        materialize_splits(
            rows,
            source_train_json_sha256=source_sha256,
            identity_manifest=_identity_manifest(rows, source_sha256),
            identity_manifest_sha256="f" * 64,
            output_dir=output_dir,
        )


def test_materializer_refuses_output_inside_repository() -> None:
    rows = _fixture_rows()
    source_sha256 = "e" * 64
    repository_output = Path(__file__).resolve().parents[1] / (
        ".vizwiz-test-output-must-not-be-created"
    )
    with pytest.raises(ValueError, match="outside the repository"):
        materialize_splits(
            rows,
            source_train_json_sha256=source_sha256,
            identity_manifest=_identity_manifest(rows, source_sha256),
            identity_manifest_sha256="f" * 64,
            output_dir=repository_output,
        )


def test_materializer_rejects_identity_manifest_for_other_source(tmp_path) -> None:
    rows = _fixture_rows()
    source_sha256 = "e" * 64
    identity = copy.deepcopy(_identity_manifest(rows, source_sha256))
    identity["annotation_train_json_sha256"] = "d" * 64
    with pytest.raises(ValueError, match="another train source"):
        materialize_splits(
            rows,
            source_train_json_sha256=source_sha256,
            identity_manifest=identity,
            identity_manifest_sha256="f" * 64,
            output_dir=tmp_path / "materialized",
        )
