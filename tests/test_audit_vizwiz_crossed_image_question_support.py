from __future__ import annotations

import pytest

from scripts.pretrained_reuse.audit_vizwiz_crossed_image_question_support import (
    _count_checkerboards,
    summarize_crossed_support,
)


def _row(image: str, question: str, target: int, support: int = 10) -> dict:
    unanswerable_votes = support if target == 0 else 10 - support
    return {
        "image": image,
        "question": question,
        "answerable": target,
        "answers": [
            {"answer": "unanswerable" if i < unanswerable_votes else "object"} for i in range(10)
        ],
    }


def test_checkerboard_requires_both_question_and_exact_image_identity() -> None:
    rows = [
        _row("image-a", "Question one", 0),
        _row("image-b", "Question one", 1),
        _row("image-a", "Question two", 1),
        _row("image-b", "Question two", 0),
    ]
    identities = {"image-a": "a" * 64, "image-b": "b" * 64}

    result = summarize_crossed_support(rows, identities)

    assert (
        result["support_thresholds"]["0"]["fully_observed_exact_image_question_checkerboards"] == 1
    )
    assert (
        result["support_thresholds"]["8"]["fully_observed_exact_image_question_checkerboards"] == 1
    )
    assert result["scope"]["image_pixels_or_model_predictions_loaded"] is False
    assert "Question one" not in str(result)
    assert "image-a" not in str(result)


def test_checkerboard_count_ignores_conflicted_cells_and_unstable_rows() -> None:
    rows = [
        _row("image-a", "Question one", 0),
        _row("image-b", "Question one", 1),
        _row("image-a", "Question two", 1),
        _row("image-b", "Question two", 0),
        _row("image-a", "Question two", 0),  # conflicting cell
        _row("image-c", "Question three", 0, support=5),
    ]
    identities = {
        "image-a": "a" * 64,
        "image-b": "b" * 64,
        "image-c": "c" * 64,
    }

    result = summarize_crossed_support(rows, identities)

    assert (
        result["support_thresholds"]["0"]["fully_observed_exact_image_question_checkerboards"] == 0
    )
    assert result["support_thresholds"]["0"]["cells_with_conflicting_publisher_labels"] == 1
    assert result["support_thresholds"]["6"]["eligible_rows"] == 5
    assert result["support_thresholds"]["8"]["eligible_rows"] == 5


def test_checkerboard_helper_counts_opposite_question_orientations() -> None:
    cells = {
        "Question one": {"a" * 64: 0, "b" * 64: 1},
        "Question two": {"a" * 64: 1, "b" * 64: 0},
        "Question three": {"a" * 64: 1, "b" * 64: 0},
    }
    assert _count_checkerboards(cells) == 2


def test_rows_missing_an_exact_media_identity_fail_closed() -> None:
    with pytest.raises(ValueError, match="lack exact media identity"):
        summarize_crossed_support([_row("missing", "Question", 1)], {"other": "a" * 64})
