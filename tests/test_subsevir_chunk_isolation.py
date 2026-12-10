import pytest

from scripts.pretrained_reuse.audit_subsevir_chunk_isolation import summarize_chunk_splits
from scripts.pretrained_reuse.audit_subsevir_publisher_split import summarize_group_overlap


def _frames(event_id: str) -> list[str]:
    return [event_id] * 12


def test_audit_rows_make_entire_shared_chunk_ineligible():
    source_ids = _frames("train-a") + _frames("validation-a") + _frames("audit-a")
    split_ids = {
        "train": {"train-a"},
        "validation": {"validation-a"},
        "sealed_audit": {"audit-a"},
    }

    chunks, safe_development_rows = summarize_chunk_splits(source_ids, split_ids, 24)

    assert len(chunks) == 2
    assert chunks[0]["contains_sealed_audit"] is False
    assert chunks[1]["contains_sealed_audit"] is True
    assert safe_development_rows == 24


def test_chunk_isolation_rejects_missing_or_duplicate_split_rows():
    source_ids = _frames("train-a") + _frames("validation-a")
    split_ids = {"train": {"train-a"}, "validation": {"validation-a"}, "sealed_audit": set()}

    with pytest.raises(ValueError, match="12 rows per Zarr event"):
        summarize_chunk_splits(source_ids[:-1], split_ids, 12)


def test_publisher_splits_flag_shared_source_groups():
    result = summarize_group_overlap(
        {"train-a", "train-b"},
        {"validation-a", "validation-b"},
        [["train-a", "validation-a"], ["train-b"], ["validation-b"]],
    )

    assert result["cross_partition_source_group_count"] == 1
    assert result["train_event_ids_in_cross_groups"] == 1
    assert result["validation_event_ids_in_cross_groups"] == 1


def test_publisher_splits_accept_fully_disjoint_source_groups():
    result = summarize_group_overlap(
        {"train-a"}, {"validation-a"}, [["train-a"], ["validation-a"]]
    )

    assert result["cross_partition_source_group_count"] == 0
    assert result["train_event_ids_eligible_after_dropping_cross_groups"] == 1
    assert result["validation_event_ids_eligible_after_dropping_cross_groups"] == 1
