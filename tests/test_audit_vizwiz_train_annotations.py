from __future__ import annotations

import copy
from pathlib import Path

import pytest

from scripts.audit_vizwiz_train_annotations import (
    _assign_question_groups,
    audit_train_annotations,
    load_train_json,
    normalize_text,
)


def _row(image: str, question: str, answerable: int = 1) -> dict:
    answer_type = "other" if answerable else "unanswerable"
    return {
        "image": image,
        "question": question,
        "answers": [
            {"answer": "yes", "answer_confidence": "yes"}
            for _ in range(10)
        ],
        "answer_type": answer_type,
        "answerable": answerable,
    }


def _fixture_rows() -> list[dict]:
    rows = [_row(f"img-{index}.jpg", f"question {index}") for index in range(12)]
    rows.extend(_row(f"repeat-{index}.jpg", "same repeated question") for index in range(3))
    return rows


def test_normalize_question_uses_nfkc_casefold_and_whitespace() -> None:
    assert normalize_text("  ＦＯＯ   Bar\n") == "foo bar"


def test_question_group_split_is_deterministic_and_disjoint() -> None:
    rows = _fixture_rows()
    assignments, counts = _assign_question_groups(rows)
    repeated = assignments[normalize_text("same repeated question")]

    assert _assign_question_groups(rows) == (assignments, counts)
    assert repeated == "train"
    assert set(assignments.values()) == {"train", "validation", "sealed_audit"}
    assert sum(counts.values()) == len(rows)


def test_split_assignment_does_not_depend_on_labels() -> None:
    rows = _fixture_rows()
    changed = copy.deepcopy(rows)
    for row in changed:
        row["answerable"] = 0
        row["answer_type"] = "unanswerable"
    assert _assign_question_groups(rows) == _assign_question_groups(changed)


def test_audit_reports_zero_question_and_image_overlap_without_sealed_labels() -> None:
    rows = _fixture_rows()
    receipt = audit_train_annotations(rows, "a" * 64)

    assert receipt["validation_or_test_annotations_loaded"] is False
    assert receipt["split_integrity"] == {
        "normalized_question_overlap": 0,
        "image_reference_overlap": 0,
        "sealed_audit_labels_summarized": False,
    }
    assert "answerable_counts" not in receipt["splits"]["sealed_audit"]
    assert sum(split["rows"] for split in receipt["splits"].values()) == len(rows)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda row: row.update(answerable=2),
        lambda row: row.update(answer_type="unanswerable"),
        lambda row: row.update(answers=[]),
    ],
)
def test_invalid_training_annotations_fail_closed(mutate) -> None:
    rows = _fixture_rows()
    mutate(rows[0])
    with pytest.raises(ValueError):
        audit_train_annotations(rows, "b" * 64)


def test_duplicate_image_reference_fails_closed() -> None:
    rows = _fixture_rows()
    rows[1]["image"] = rows[0]["image"]
    with pytest.raises(ValueError, match="duplicate image"):
        audit_train_annotations(rows, "c" * 64)


def test_blank_human_answer_is_preserved_as_valid_upstream_record() -> None:
    rows = _fixture_rows()
    rows[0]["answers"][0]["answer"] = ""
    receipt = audit_train_annotations(rows, "d" * 64)
    assert receipt["record_count"] == len(rows)


def test_loader_rejects_validation_and_test_filenames_before_reading(tmp_path: Path) -> None:
    for filename in ("val.json", "test.json"):
        path = tmp_path / filename
        path.write_text("not opened", encoding="utf-8")
        with pytest.raises(ValueError, match="train.json"):
            load_train_json(path)


def test_loader_requires_the_pinned_training_source_hash(tmp_path: Path) -> None:
    path = tmp_path / "train.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        load_train_json(path)
