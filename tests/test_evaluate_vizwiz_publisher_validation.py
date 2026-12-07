from __future__ import annotations

from scripts.evaluate_vizwiz_publisher_validation import _question_strata


def _row(question: str, answerable: int, answer_type: str = "other") -> dict:
    return {
        "answer_type": answer_type,
        "answerable": answerable,
        "answers": [
            {
                "answer": "object" if answerable else "unanswerable",
                "answer_confidence": "yes",
            }
            for _ in range(10)
        ],
        "image": f"{question}.jpg",
        "question": question,
    }


def test_external_metrics_separate_train_development_and_unseen_questions() -> None:
    train = [_row("seen train", 1)]
    development = [_row("seen dev", 0)]
    rows = [_row("seen train", 1), _row("seen dev", 0), _row("new question", 1)]
    strata = _question_strata(rows, train, development)

    assert [int(mask.sum()) for mask in strata.values()] == [1, 1, 1]
    assert strata["train_question_seen"].tolist() == [True, False, False]
    assert strata["development_question_seen_only"].tolist() == [False, True, False]
    assert strata["question_unseen_in_train_and_development"].tolist() == [
        False,
        False,
        True,
    ]
