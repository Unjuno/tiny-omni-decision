from __future__ import annotations

import pytest

from scripts.pretrained_reuse.audit_avps360_query_switch import PRIMARY_ARMS, summarize


def _example(example_id: str, window_id: str, target: list[float]) -> dict:
    return {
        "id": example_id,
        "window_id": window_id,
        "source_split": "train",
        "target_probabilities": target,
        "room": "room-a",
    }


def _prediction(arm: str, example_id: str, probs: list[float], target: list[float]) -> dict:
    return {
        "arm": arm,
        "example_id": example_id,
        "predicted_probabilities": probs,
        "target_probabilities": target,
    }


def test_summarize_counts_disjoint_query_targets_and_switch_correctly() -> None:
    examples = [
        _example("a", "w1", [1.0, 0.0]),
        _example("b", "w1", [0.0, 1.0]),
        _example("c", "w2", [1.0, 0.0]),
    ]
    predictions = []
    for arm in PRIMARY_ARMS:
        predictions.extend(
            [
                _prediction(arm, "a", [0.9, 0.1], [1.0, 0.0]),
                _prediction(arm, "b", [0.1, 0.9], [0.0, 1.0]),
                _prediction(arm, "c", [0.9, 0.1], [1.0, 0.0]),
            ]
        )

    result = summarize(examples, predictions)

    assert result["unique_windows"] == 2
    assert result["windows_with_multiple_queries"] == 1
    assert result["all_within_window_query_pairs"] == 1
    assert result["pairs_with_disjoint_target_mode_sets"] == 1
    assert result["pairs_with_disjoint_target_support"] == 1
    for arm in PRIMARY_ARMS:
        assert result["arms"][arm]["prediction_changed_on_disjoint_mode_pairs"] == 1
        assert result["arms"][arm]["both_queries_top1_mode_correct_pairs"] == 1


def test_mode_ties_are_all_accepted_but_full_support_can_overlap() -> None:
    examples = [
        _example("a", "w1", [0.5, 0.5, 0.0]),
        _example("b", "w1", [0.0, 0.4, 0.6]),
    ]
    predictions = []
    for arm in PRIMARY_ARMS:
        predictions.extend(
            [
                _prediction(arm, "a", [0.1, 0.9, 0.0], [0.5, 0.5, 0.0]),
                _prediction(arm, "b", [0.0, 0.1, 0.9], [0.0, 0.4, 0.6]),
            ]
        )

    result = summarize(examples, predictions)

    assert result["pairs_with_disjoint_target_mode_sets"] == 1
    assert result["pairs_with_disjoint_target_support"] == 0
    for arm in PRIMARY_ARMS:
        assert result["arms"][arm]["both_queries_top1_mode_correct_pairs"] == 1


def test_summarize_rejects_non_train_examples() -> None:
    examples = [_example("a", "w1", [1.0, 0.0])]
    examples[0]["source_split"] = "validation"
    predictions = [_prediction(arm, "a", [1.0, 0.0], [1.0, 0.0]) for arm in PRIMARY_ARMS]

    with pytest.raises(ValueError, match="only source-TRAIN"):
        summarize(examples, predictions)


def test_summarize_rejects_prediction_id_or_target_mismatch() -> None:
    examples = [_example("a", "w1", [1.0, 0.0])]
    predictions = [_prediction(arm, "a", [1.0, 0.0], [0.0, 1.0]) for arm in PRIMARY_ARMS]

    with pytest.raises(ValueError, match="saved target differs"):
        summarize(examples, predictions)


def test_summarize_rejects_non_normalized_probabilities() -> None:
    examples = [_example("a", "w1", [1.0, 0.0])]
    predictions = [_prediction(arm, "a", [0.6, 0.6], [1.0, 0.0]) for arm in PRIMARY_ARMS]

    with pytest.raises(ValueError, match="do not sum to one"):
        summarize(examples, predictions)
