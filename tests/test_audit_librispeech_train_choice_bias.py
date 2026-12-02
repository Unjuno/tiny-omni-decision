import pytest

from scripts.pretrained_reuse.audit_librispeech_train_choice_bias import (
    _expected_top_rule,
    audit_rows,
)


def _row(sample_id, target_index, options):
    return {
        "sample_id": sample_id,
        "target_index": target_index,
        "target_text": options[target_index],
        "options_by_condition": {
            "random_distractors": options,
            "hard_distractors": options,
        },
    }


def test_uniform_tie_break_scores_partial_credit_for_a_length_tie():
    assert _expected_top_rule([4, 4, 8, 10], 0, "shortest") == 0.5
    assert _expected_top_rule([4, 4, 8, 10], 2, "median") == pytest.approx(1 / 3)


def test_audit_exposes_hard_median_length_bias_and_balanced_positions():
    rows = [
        _row("a", 0, ["ONE TWO", "A", "B C D", "E F G H"]),
        _row("b", 1, ["A", "ONE TWO", "B C D", "E F G H"]),
        _row("c", 2, ["A", "B", "ONE TWO", "E F G H"]),
        _row("d", 3, ["A", "B", "C", "ONE TWO"]),
    ]
    result = audit_rows(rows)
    for condition in ("random_distractors", "hard_distractors"):
        assert result["conditions"][condition]["target_index_counts"] == {
            0: 1,
            1: 1,
            2: 1,
            3: 1,
        }
        assert result["conditions"][condition]["target_text_mismatch_count"] == 0
        assert result["conditions"][condition]["within_question_duplicate_option_rows"] == 0


def test_audit_rejects_duplicate_sample_ids():
    row = _row("duplicate", 0, ["TARGET", "OTHER", "THIRD", "FOURTH"])
    with pytest.raises(ValueError, match="malformed or duplicate"):
        audit_rows([row, row])
