from __future__ import annotations

import hashlib
import json

import pytest

from scripts.audit_vizwiz_train_crowd_quality import (
    load_train_jsonl,
    summarize_train_rows,
)


def _row(image: str, question: str, label: int, unanswerable_votes: int) -> dict:
    answer_type = "unanswerable" if label == 0 else "other"
    answers = [
        {"answer": "unanswerable", "answer_confidence": "yes"}
        for _ in range(unanswerable_votes)
    ] + [
        {"answer": f"visible object {index}", "answer_confidence": "maybe"}
        for index in range(10 - unanswerable_votes)
    ]
    return {
        "image": image,
        "question": question,
        "answers": answers,
        "answer_type": answer_type,
        "answerable": label,
    }


def test_train_quality_summary_aggregates_votes_groups_and_never_emits_text() -> None:
    rows = [
        _row("private-a.jpg", "What is shown?", 0, 7),
        _row("private-b.jpg", "what is shown?", 1, 2),
        _row("private-c.jpg", "Another question", 1, 5),
    ]

    result = summarize_train_rows(rows, "a" * 64)

    assert result["rows"] == 3
    assert result["publisher_label_vs_strict_crowd_majority_by_label"] == {
        "0": {"agree": 1, "conflict": 0, "tie": 0},
        "1": {"agree": 1, "conflict": 0, "tie": 1},
    }
    assert result["normalized_question_groups"]["mixed_answerability_label_groups"] == 1
    assert result["normalized_question_groups"]["rows_in_mixed_label_groups"] == 2
    assert result["raw_questions_answers_and_media_ids_included"] is False
    serialized = json.dumps(result)
    for private_value in ("What is shown?", "visible object", "private-a.jpg"):
        assert private_value not in serialized


def test_train_quality_summary_rejects_malformed_crowd_fields() -> None:
    row = _row("a.jpg", "Question", 1, 0)
    row["answers"][0]["answer_confidence"] = "unknown"

    with pytest.raises(ValueError, match="malformed crowd fields"):
        summarize_train_rows([row], "a" * 64)


def test_loader_requires_exact_train_split_filename_and_sha(tmp_path) -> None:
    train_path = tmp_path / "train.jsonl"
    train_path.write_text(json.dumps(_row("a.jpg", "Question", 1, 0)) + "\n", encoding="utf-8")
    digest = hashlib.sha256(train_path.read_bytes()).hexdigest()

    rows, actual_sha256 = load_train_jsonl(train_path, digest)

    assert len(rows) == 1
    assert actual_sha256 == digest
    with pytest.raises(ValueError, match="does not match"):
        load_train_jsonl(train_path, "b" * 64)
    validation_path = tmp_path / "validation.jsonl"
    validation_path.write_bytes(train_path.read_bytes())
    with pytest.raises(ValueError, match="train.jsonl"):
        load_train_jsonl(validation_path, digest)
