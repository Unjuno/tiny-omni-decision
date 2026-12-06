from __future__ import annotations

import hashlib
import json

import pytest

from scripts.audit_vizwiz_train_vote_distribution import (
    load_pinned_train_jsonl,
    summarize_train_votes,
)


def _row(answer_type: str, label: int, unanswerable_votes: int) -> dict:
    return {
        "answer_type": answer_type,
        "answerable": label,
        "image": "private-image.jpg",
        "question": "private question text",
        "answers": [
            {"answer": "unanswerable" if index < unanswerable_votes else "object"}
            for index in range(10)
        ],
    }


def test_summary_reports_type_conditioned_vote_support_without_row_content() -> None:
    result = summarize_train_votes(
        [
            _row("other", 0, 8),
            _row("other", 0, 5),
            _row("yes/no", 1, 1),
            _row("yes/no", 1, 7),
        ]
    )

    assert result["rows"] == 4
    assert result["scope"]["train_split_only"] is True
    assert result["scope"]["raw_text_or_ids_emitted"] is False
    assert result["by_answer_type_and_publisher_label"]["other|unanswerable"] == {
        "rows": 2,
        "crowd_strict_majority_supports_publisher_label": 1,
        "crowd_strict_majority_conflicts_with_publisher_label": 0,
        "crowd_ties": 1,
        "mean_binary_vote_entropy_bits": pytest.approx(0.8609640474436812),
        "unanswerable_vote_count_histogram": {
            str(value): int(value in {5, 8}) for value in range(11)
        },
    }
    serialized = json.dumps(result)
    assert "private question text" not in serialized
    assert "private-image.jpg" not in serialized
    assert "unanswerable" not in serialized.split("by_answer_type_and_publisher_label")[0]


@pytest.mark.parametrize(
    "row",
    [
        {"answer_type": "unknown", "answerable": 1, "answers": [{}] * 10},
        {"answer_type": "other", "answerable": 2, "answers": [{}] * 10},
        {"answer_type": "other", "answerable": 1, "answers": [{}] * 9},
    ],
)
def test_summary_fails_closed_on_invalid_rows(row: dict) -> None:
    with pytest.raises(ValueError):
        summarize_train_votes([row])


def test_loader_requires_exact_frozen_split_hash_and_filename(tmp_path) -> None:
    source = tmp_path / "train.jsonl"
    source.write_text(json.dumps(_row("other", 1, 0)) + "\n", encoding="utf-8")
    assert hashlib.sha256(source.read_bytes()).hexdigest() != (
        "7526cfeec4dd6c35ffec18816a421ea1ecb1fb12a6ca364c5b97834fc6230738"
    )
    with pytest.raises(ValueError, match="SHA-256"):
        load_pinned_train_jsonl(source)
    with pytest.raises(ValueError, match="train.jsonl"):
        load_pinned_train_jsonl(tmp_path / "validation.jsonl")
