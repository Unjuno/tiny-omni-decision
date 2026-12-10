from __future__ import annotations

import pytest

from scripts.pretrained_reuse.audit_librispeech_other500_group_support import (
    BASELINE_SUBSETS,
    TARGET_SUBSET,
    audit_records,
    parse_chapters,
)
from scripts.pretrained_reuse.audit_librispeech_other500_residual_group_support import (
    residual_candidates,
)


def _line(chapter: str, reader: str, project: str, book: str, title: str, subset: str) -> str:
    return "|".join([chapter, reader, "1.00", subset, project, book, "Chapter", title])


def test_residual_gate_excludes_any_previously_used_identity_key() -> None:
    records = parse_chapters(
        [
            _line("1", "r1", "p1", "b1", "Book One", "dev-clean"),
            _line("2", "r2", "p2", "b2", "Book Two", TARGET_SUBSET),
            _line("3", "r1", "p3", "b3", "Book Three", TARGET_SUBSET),
            _line("4", "r4", "p4", "b4", "Book One", TARGET_SUBSET),
            _line("5", "r5", "p5", "b5", "Book Five", TARGET_SUBSET),
        ]
    )
    selected = [records[1]]

    remaining = residual_candidates(records, selected, BASELINE_SUBSETS)

    assert [row["chapter_id"] for row in remaining] == ["5"]


def test_frozen_selector_reproduction_must_match_selected_rows() -> None:
    records = parse_chapters(
        [
            _line("1", "r1", "p1", "b1", "Book One", "dev-clean"),
            *[
                _line(str(i), f"r{i}", f"p{i}", f"b{i}", f"Book {i}", TARGET_SUBSET)
                for i in range(2, 8)
            ],
        ]
    )
    selected = audit_records(records)["selected_candidate_rows"]
    assert residual_candidates(records, selected, BASELINE_SUBSETS) == []

    with pytest.raises(ValueError, match="come from train-other-500"):
        residual_candidates(records, [records[0]], BASELINE_SUBSETS)
