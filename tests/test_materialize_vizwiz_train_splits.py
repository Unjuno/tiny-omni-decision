from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from scripts.audit_vizwiz_train_annotations import _assign_source_groups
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


def test_materializes_grouped_rows_and_holdout_ids_only(tmp_path) -> None:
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
    holdout_ids = (output_dir / "source_holdout_ids.txt").read_text().splitlines()
    assert len(train) + len(validation) + len(holdout_ids) == len(rows)
    assert manifest["source_holdout_labels_materialized"] is False
    assert manifest["source_holdout_eligible_as_blind_sealed_audit"] is False
    assert manifest["split_integrity"]["media_identity_overlap"] == 0
    assert {row["image"] for row in train}.isdisjoint(holdout_ids)
    assert {row["image"] for row in validation}.isdisjoint(holdout_ids)
    combined = {row["image"]: "train" for row in train}
    combined.update({row["image"]: "validation" for row in validation})
    combined.update({image_id: "source_holdout" for image_id in holdout_ids})
    assert combined[rows[0]["image"]] == combined[rows[1]["image"]]
    for filename, file_info in manifest["files"].items():
        payload = (output_dir / filename).read_bytes()
        assert len(payload) == file_info["bytes"]
        assert hashlib.sha256(payload).hexdigest() == file_info["sha256"]


def test_holdout_labels_are_not_read_or_materialized(tmp_path) -> None:
    rows = _fixture_rows()
    source_sha256 = "e" * 64
    identity = _identity_manifest(rows, source_sha256)
    assignments, _, _ = _assign_source_groups(
        rows, image_identity_sha256=identity["image_id_to_sha256"]
    )

    class ProtectedRow(dict):
        def __getitem__(self, key):
            if key in {"answerable", "answer_type", "answers"}:
                raise AssertionError("holdout label field was accessed")
            return super().__getitem__(key)

        def get(self, key, default=None):
            if key in {"answerable", "answer_type", "answers"}:
                raise AssertionError("holdout label field was accessed")
            return super().get(key, default)

    protected_rows = [
        ProtectedRow(row) if assignments[row["image"]] == "source_holdout" else row
        for row in rows
    ]
    materialize_splits(
        protected_rows,
        source_train_json_sha256=source_sha256,
        identity_manifest=identity,
        identity_manifest_sha256="f" * 64,
        output_dir=tmp_path / "materialized",
    )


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
