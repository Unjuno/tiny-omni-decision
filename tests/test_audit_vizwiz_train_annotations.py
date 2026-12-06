from __future__ import annotations

from pathlib import Path

import pytest

from scripts.audit_vizwiz_train_annotations import (
    _answerability_vote_summary,
    _assign_source_groups,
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


def test_answerability_summary_uses_crowd_votes_without_returning_text() -> None:
    answers = [
        {"answer": "unanswerable", "answer_confidence": "yes"}
        for _ in range(6)
    ] + [
        {"answer": "book", "answer_confidence": "yes"}
        for _ in range(4)
    ]
    assert _answerability_vote_summary(0, answers) == (6, "agree")
    assert _answerability_vote_summary(1, answers) == (6, "conflict")
    tie_answers = [
        {"answer": "unanswerable", "answer_confidence": "yes"}
        for _ in range(5)
    ] + [
        {"answer": "book", "answer_confidence": "yes"}
        for _ in range(5)
    ]
    assert _answerability_vote_summary(0, tie_answers) == (5, "tie")


def test_question_group_split_is_deterministic_and_disjoint() -> None:
    rows = _fixture_rows()
    assignments, counts, components = _assign_source_groups(rows)
    repeated = {
        assignments[row["image"]]
        for row in rows
        if normalize_text(row["question"]) == normalize_text("same repeated question")
    }

    assert _assign_source_groups(rows) == (assignments, counts, components)
    assert len(repeated) == 1
    assert set(assignments.values()) == {"train", "validation"}
    assert sum(counts.values()) == len(rows)


def test_audit_reports_two_group_disjoint_splits_without_loading_publisher_audit() -> None:
    rows = _fixture_rows()
    receipt = audit_train_annotations(rows, "a" * 64)

    assert receipt["validation_or_test_annotations_loaded"] is False
    assert receipt["split_integrity"] == {
        "normalized_question_overlap": 0,
        "image_reference_overlap": 0,
        "media_identity_checked": False,
        "media_identity_overlap": None,
        "publisher_validation_or_test_annotations_loaded": False,
    }
    assert set(receipt["splits"]) == {"train", "validation"}
    assert all("answerable_counts" in split for split in receipt["splits"].values())
    assert sum(split["rows"] for split in receipt["splits"].values()) == len(rows)


def test_duplicate_media_identity_connects_different_question_groups() -> None:
    rows = _fixture_rows()
    image_hashes = {
        row["image"]: f"{index:064x}" for index, row in enumerate(rows, start=1)
    }
    image_hashes[rows[1]["image"]] = image_hashes[rows[0]["image"]]

    assignments, _, components = _assign_source_groups(
        rows, image_identity_sha256=image_hashes
    )
    assert assignments[rows[0]["image"]] == assignments[rows[1]["image"]]
    assert components[rows[0]["image"]] == components[rows[1]["image"]]

    receipt = audit_train_annotations(rows, "f" * 64, image_identity_sha256=image_hashes)
    assert receipt["split_integrity"]["media_identity_checked"] is True
    assert receipt["split_integrity"]["media_identity_overlap"] == 0


def test_image_identity_manifest_must_cover_every_train_image() -> None:
    rows = _fixture_rows()
    hashes = {row["image"]: "a" * 64 for row in rows[:-1]}
    with pytest.raises(ValueError, match="cover exactly"):
        audit_train_annotations(rows, "a" * 64, image_identity_sha256=hashes)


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
