from __future__ import annotations

import pytest

from scripts.pretrained_reuse.audit_egoviz120_index import summarize_rows


def row(chunk_id: str, category: str, group_id: str, sequence_id: str) -> dict[str, str]:
    return {
        "chunk_id": chunk_id,
        "category": category,
        "group_id": group_id,
        "sequence_id": sequence_id,
    }


def test_summary_counts_groups_instead_of_clip_rows() -> None:
    summary = summarize_rows(
        [
            row("a", "mopping_floor", "g1", "s1"),
            row("b", "mopping_floor", "g1", "s1"),
            row("c", "cooking_food", "g2", "s2"),
        ]
    )

    assert summary["rows"] == 3
    assert summary["unique_capture_sessions"] == 2
    assert summary["category_support"] == {
        "cooking_food": {"clips": 1, "capture_sessions": 1},
        "mopping_floor": {"clips": 2, "capture_sessions": 1},
    }


def test_summary_reports_duplicate_clip_ids_without_raw_text() -> None:
    summary = summarize_rows(
        [
            row("same", "mopping_floor", "g1", "s1"),
            row("same", "mopping_floor", "g1", "s1"),
        ]
    )

    assert summary["duplicate_chunk_id_excess_rows"] == 1
    assert "title" not in summary
    assert "description" not in summary


def test_summary_rejects_missing_group_identity() -> None:
    item = row("a", "mopping_floor", "g1", "s1")
    item["group_id"] = ""

    with pytest.raises(ValueError, match="identity fields are missing"):
        summarize_rows([item])


def test_summary_rejects_empty_index() -> None:
    with pytest.raises(ValueError, match="index has no rows"):
        summarize_rows([])
