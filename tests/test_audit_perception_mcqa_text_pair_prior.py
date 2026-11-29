import numpy as np
import pytest

from scripts.audit_perception_mcqa_text_pair_prior import (
    summarize_by_reasoning,
    text_pair_prior_logits,
)


def _row(options, target, *, reasoning="descriptive", sample_id="sample", video_id="video"):
    return {
        "question": "Which object moved?",
        "options": options,
        "target": target,
        "reasoning_type": reasoning,
        "sample_id": sample_id,
        "video_id": video_id,
    }


def test_text_pair_prior_uses_train_only_pair_frequencies_and_smoothing():
    train = [
        _row(["Red ball", "blue cup", "green box"], 0, sample_id="t1"),
        _row(["Red ball", "blue cup", "green box"], 0, sample_id="t2"),
        _row(["Red ball", "blue cup", "green box"], 1, sample_id="t3"),
    ]
    validation = [_row(["RED BALL", "blue cup", "green box"], 0)]

    logits, coverage = text_pair_prior_logits(train, validation)

    assert logits.shape == (1, 3)
    assert logits[0, 0] > logits[0, 1] > logits[0, 2]
    assert coverage == {
        "candidate_option_pairs": 3,
        "candidate_pairs_seen_in_train": 3,
        "candidate_pair_coverage": 1.0,
        "validation_questions_with_all_three_pairs_seen": 1,
        "validation_questions_with_any_pair_seen": 1,
    }


def test_text_pair_prior_tracks_question_templates_that_need_video_evidence():
    train = [
        _row(["A", "B", "C"], 0, sample_id="t1"),
        _row(["A", "B", "C"], 1, sample_id="t2"),
        _row(["A", "B", "C"], 2, sample_id="t3"),
    ]
    validation = [_row(["A", "B", "C"], 2)]

    logits, _ = text_pair_prior_logits(train, validation)
    metrics = summarize_by_reasoning(logits, validation)

    assert np.allclose(logits, logits[0, 0])
    assert metrics["overall"]["accuracy"] == 0.0
    assert metrics["overall"]["count"] == 1
    assert metrics["reasoning_counts"] == {"descriptive": 1}


def test_text_pair_prior_rejects_invalid_smoothing():
    with pytest.raises(ValueError, match="alpha"):
        text_pair_prior_logits([], [], alpha=0.0)
