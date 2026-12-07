from __future__ import annotations

from scripts.audit_vizwiz_publisher_validation import audit_rows


def _row(image: str, question: str, answerable: int) -> dict:
    return {
        "answer_type": "other" if answerable else "unanswerable",
        "answerable": answerable,
        "answers": [
            {
                "answer": "object" if answerable else "unanswerable",
                "answer_confidence": "yes",
            }
            for _ in range(10)
        ],
        "image": image,
        "question": question,
    }


def test_audit_reports_question_overlap_without_image_overlap() -> None:
    train = [_row("train.jpg", "What is this?", 1), _row("other.jpg", "Is it red?", 0)]
    validation = [
        _row("val.jpg", "  WHAT is this?  ", 1),
        _row("different.jpg", "Can you identify it?", 0),
    ]

    result = audit_rows(train, validation)

    assert result["cross_split"]["train_image_filename_overlap"] == 0
    assert result["cross_split"]["normalized_question_type_overlap"] == 1
    assert result["cross_split"]["validation_rows_with_train_question"] == 1
    assert result["cross_split"]["validation_rows_with_unseen_question"] == 1
    assert result["question_only_training_majority_baseline"]["all_validation"] == {
        "rows": 2,
        "accuracy": 0.5,
        "balanced_accuracy": 0.5,
        "confusion_tn_fp_fn_tp": [0, 1, 0, 1],
    }


def test_audit_rejects_incomplete_crowd_annotations() -> None:
    train = [_row("train.jpg", "What is this?", 1)]
    validation = [_row("val.jpg", "What is this?", 1)]
    validation[0]["answers"].pop()

    try:
        audit_rows(train, validation)
    except ValueError as exc:
        assert str(exc) == "invalid VizWiz annotation row"
    else:
        raise AssertionError("expected malformed annotation to fail closed")
