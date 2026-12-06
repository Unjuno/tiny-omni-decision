from __future__ import annotations

import hashlib
import json

import pytest

from scripts.audit_vizwiz_train_annotations import normalize_text
from scripts.audit_vizwiz_validation_vote_alignment import analyze_vote_alignment


def _pair(target: int, unanswerable_votes: int, p_answerable: float) -> tuple[dict, dict]:
    question = "Can you identify the object?"
    answers = [
        {"answer": "unanswerable" if index < unanswerable_votes else "object"}
        for index in range(10)
    ]
    row = {
        "answer_type": "unanswerable" if target == 0 else "other",
        "answerable": target,
        "answers": answers,
        "image": "private-image.jpg",
        "question": question,
    }
    prediction = {
        "condition": "paired",
        "image_asset_sha256": hashlib.sha256(b"asset").hexdigest(),
        "option_order": ["unanswerable", "answerable"],
        "probabilities": [1 - p_answerable, p_answerable],
        "question_group_sha256": hashlib.sha256(
            normalize_text(question).encode("utf-8")
        ).hexdigest(),
        "row_index": 0,
        "target": "answerable" if target else "unanswerable",
    }
    return row, prediction


def test_vote_alignment_reports_ambiguity_strata_without_row_content() -> None:
    pairs = [
        _pair(1, 0, 0.9),
        _pair(1, 5, 0.7),
        _pair(0, 10, 0.1),
        _pair(0, 2, 0.8),
    ]
    rows = [pair[0] for pair in pairs]
    predictions = [pair[1] for pair in pairs]
    for index, prediction in enumerate(predictions):
        prediction["row_index"] = index

    result = analyze_vote_alignment(rows, predictions)

    assert result["rows"] == 4
    assert result["scope"]["checkpoint_selection_or_tuning"] is False
    assert result["overall"]["question_groups"] == 1
    assert result["crowd_majority_relation_to_publisher_label"] == {
        "majority_support": 2,
        "tie": 1,
        "majority_conflict": 1,
    }
    assert result["vote_support_band_counts"] == {
        "minority_or_weak": 1,
        "tie": 1,
        "moderate": 0,
        "strong": 2,
    }
    assert result["overall"]["accuracy_vs_publisher_label"] == pytest.approx(0.75)
    assert result["overall"]["brier_vs_publisher_label"] == pytest.approx(0.375)
    assert result["overall"]["mean_crowd_answerable_fraction"] == pytest.approx(0.575)
    assert result["overall"]["soft_brier_vs_ten_vote_fraction"] == pytest.approx(0.03)
    assert result["by_publisher_label"]["unanswerable"]["rows"] == 2
    serialized = json.dumps(result)
    assert "private-image.jpg" not in serialized
    assert "Can you identify" not in serialized
    assert "object" not in serialized


def test_vote_alignment_rejects_reordered_or_mismatched_predictions() -> None:
    row, prediction = _pair(1, 0, 0.8)
    prediction["question_group_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="question-group hash"):
        analyze_vote_alignment([row], [prediction])


def test_vote_alignment_rejects_validation_target_or_option_mismatch() -> None:
    row, prediction = _pair(0, 10, 0.1)
    prediction["option_order"] = ["answerable", "unanswerable"]
    with pytest.raises(ValueError, match="option order"):
        analyze_vote_alignment([row], [prediction])

    prediction["option_order"] = ["unanswerable", "answerable"]
    prediction["target"] = "answerable"
    with pytest.raises(ValueError, match="target disagrees"):
        analyze_vote_alignment([row], [prediction])


def test_vote_alignment_rejects_invalid_probabilities_and_vote_count() -> None:
    row, prediction = _pair(1, 0, 0.8)
    prediction["probabilities"] = [0.1, 0.8]
    with pytest.raises(ValueError, match="probabilities"):
        analyze_vote_alignment([row], [prediction])

    row["answers"] = row["answers"][:9]
    with pytest.raises(ValueError, match="ten crowd answers"):
        analyze_vote_alignment([row], [_pair(1, 0, 0.8)[1]])
