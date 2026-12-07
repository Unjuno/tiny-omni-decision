from __future__ import annotations

import numpy as np

from scripts.evaluate_vizwiz_publisher_validation import (
    _question_strata,
    _summarize_predictions,
)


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
    rows = [
        _row("seen train", 1),
        _row("seen dev", 0, "unanswerable"),
        _row("new question", 1),
    ]
    strata = _question_strata(rows, train, development)
    probabilities = np.asarray([[0.2, 0.8], [0.7, 0.3], [0.4, 0.6]])

    result = _summarize_predictions(probabilities, rows, strata)

    assert [int(mask.sum()) for mask in strata.values()] == [1, 1, 1]
    assert result["overall"]["accuracy"] == 1.0
    assert result["by_question_stratum"]["train_question_seen"]["rows"] == 1
    assert result["by_question_stratum"]["development_question_seen_only"]["rows"] == 1
    assert (
        result["by_question_stratum"]["question_unseen_in_train_and_development"][
            "rows"
        ]
        == 1
    )
    assert result["by_answer_type"]["unanswerable"]["rows"] == 1
