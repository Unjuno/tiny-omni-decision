import pytest

from scripts.analyze_native_decision_coverage import _account, decision_identity


def test_decision_identity_uses_observation_and_ignores_option_order():
    first = {
        "modality": "image",
        "observation": "img:1",
        "question": "  Which COLOR?\n",
        "options": ["Red", " Blue "],
    }
    permuted = {**first, "question": "which color?", "options": ["blue", "RED"]}
    other_observation = {**first, "observation": "img:2"}

    assert decision_identity(first) == decision_identity(permuted)
    assert decision_identity(first) != decision_identity(other_observation)


def test_account_matches_expected_counts_and_source_coverage():
    rows = [
        {"modality": "image", "observation": "img:1", "question": "Which?",
         "options": ["a", "b"], "target_index": 0, "source": "src"},
        {"modality": "image", "observation": "img:2", "question": "Which?",
         "options": ["b", "a"], "target_index": 0, "source": "src"},
    ]
    result = _account(
        rows,
        [[0, 1], [0, 1]],
        2,
        {"consumed": 4, "unique_questions": 2, "repeated_questions": 2,
         "unique_observations": 2},
    )
    assert result["unique_decision_inputs"] == 2
    assert result["source_counts"]["src"]["unique_observations"] == 2


def test_account_rejects_conflicting_labels_for_same_input():
    row = {
        "modality": "image",
        "observation": "img:1",
        "question": "Which?",
        "options": ["a", "b"],
        "target_index": 0,
        "source": "src",
    }
    conflicting = {**row, "id": "different-row", "target_index": 1}
    with pytest.raises(ValueError, match="conflicting targets"):
        _account(
            [row, conflicting],
            [[0, 1]],
            1,
            {"consumed": 2, "unique_questions": 2, "repeated_questions": 0,
             "unique_observations": 1},
        )
