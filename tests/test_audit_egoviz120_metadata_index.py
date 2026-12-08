from __future__ import annotations

import hashlib
import sys
from types import ModuleType, SimpleNamespace

import pytest

from scripts.pretrained_reuse.audit_egoviz120_metadata_index import (
    IDENTITY_COLUMNS,
    assign_group_splits,
    build_receipts,
)


def _rows() -> list[dict[str, object]]:
    return [
        {"chunk_id": "a", "group_id": "g1", "sequence_id": "s1", "mcap_bytes": 10},
        {"chunk_id": "b", "group_id": "g1", "sequence_id": "s2", "mcap_bytes": 20},
        {"chunk_id": "c", "group_id": "g2", "sequence_id": "s3", "mcap_bytes": 30},
        # A sequence shared by groups connects them into one split component.
        {"chunk_id": "d", "group_id": "g3", "sequence_id": "s4", "mcap_bytes": 40},
        {"chunk_id": "e", "group_id": "g4", "sequence_id": "s4", "mcap_bytes": 50},
    ]


def test_group_split_is_deterministic_and_keeps_connected_groups_together() -> None:
    first, groups = assign_group_splits(_rows(), seed=17)
    second, second_groups = assign_group_splits(_rows(), seed=17)

    assert first == second
    assert groups == second_groups
    assert groups["g3"] == groups["g4"]
    assert first["d"] == first["e"]


def test_group_split_rejects_duplicate_clip_ids() -> None:
    rows = _rows()
    rows.append(dict(rows[0]))

    with pytest.raises(ValueError, match="duplicate chunk_id"):
        assign_group_splits(rows)


def test_receipt_reads_only_identity_columns_and_hash_binds_index(
    tmp_path, monkeypatch
) -> None:
    index_path = tmp_path / "index.parquet"
    index_path.write_bytes(b"pinned parquet test fixture")
    observed_columns = []

    def read_table(_path, *, columns):
        observed_columns.extend(columns)
        return SimpleNamespace(to_pylist=lambda: _rows())

    arrow_module = ModuleType("pyarrow")
    parquet_module = ModuleType("pyarrow.parquet")
    parquet_module.read_table = read_table
    arrow_module.parquet = parquet_module
    monkeypatch.setitem(sys.modules, "pyarrow", arrow_module)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", parquet_module)

    expected = hashlib.sha256(index_path.read_bytes()).hexdigest()
    receipt, assignments = build_receipts(index_path, expected_sha256=expected)

    assert observed_columns == list(IDENTITY_COLUMNS)
    assert receipt["labels_loaded"] is False
    assert receipt["media_loaded"] is False
    assert receipt["split_integrity"] == {"group_overlap": 0, "sequence_overlap": 0}
    assert len(assignments["assignments"]) == len(_rows())


def test_receipt_fails_closed_on_index_hash_mismatch(tmp_path) -> None:
    index_path = tmp_path / "index.parquet"
    index_path.write_bytes(b"not the expected index")

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        build_receipts(index_path, expected_sha256="0" * 64)
