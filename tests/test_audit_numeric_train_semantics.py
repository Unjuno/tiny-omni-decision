import json

import pytest

from scripts.pretrained_reuse.audit_numeric_train_semantics import (
    audit_rows,
    derive_public_answers,
)


def _state(items):
    return json.dumps(items, separators=(",", ":"))


def test_derives_unique_extreme_from_public_inputs_and_is_option_order_invariant():
    question = "Pick the item whose cost is smallest."
    state = _state([{"id": "A", "cost": 7}, {"id": "B", "cost": 2}])
    options = ["Item A.", "Item B."]
    task, answers = derive_public_answers(question, state, options)
    reversed_task, reversed_answers = derive_public_answers(
        question, state, list(reversed(options))
    )
    assert task == "extremum:cost:smallest"
    assert answers == {"Item B."}
    assert (reversed_task, reversed_answers) == (task, answers)


def test_reports_tied_extrema_as_multiple_semantically_valid_answers():
    task, answers = derive_public_answers(
        "Pick the item whose risk is largest.",
        _state([{"id": "A", "risk": 8}, {"id": "B", "risk": 8}]),
        ["Item A.", "Item B."],
    )
    assert task == "extremum:risk:largest"
    assert answers == {"Item A.", "Item B."}


def test_count_uses_question_threshold_and_includes_zero():
    task, answers = derive_public_answers(
        "Count the items whose risk does not exceed 4.",
        _state([{"id": "A", "risk": 5}, {"id": "B", "risk": 4}]),
        ["0", "1", "2"],
    )
    assert task == "count:risk_not_exceed"
    assert answers == {"1"}


def test_filtered_min_cost_uses_explicit_none_answer_when_no_item_qualifies():
    task, answers = derive_public_answers(
        "Choose the cheapest item with risk no greater than 4; "
        "choose none if there is no qualifying item.",
        _state([{"id": "A", "cost": 1, "risk": 5}]),
        ["Item A.", "No item qualifies."],
    )
    assert task == "filter_min_cost:risk_not_exceed"
    assert answers == {"No item qualifies."}


def test_filtered_min_cost_reports_a_tie_instead_of_breaking_it_arbitrarily():
    task, answers = derive_public_answers(
        "Choose the cheapest item with risk no greater than 4; "
        "choose none if there is no qualifying item.",
        _state(
            [
                {"id": "A", "cost": 2, "risk": 4},
                {"id": "B", "cost": 2, "risk": 1},
                {"id": "C", "cost": 1, "risk": 9},
            ]
        ),
        ["Item A.", "Item B.", "Item C.", "No item qualifies."],
    )
    assert task == "filter_min_cost:risk_not_exceed"
    assert answers == {"Item A.", "Item B."}


def test_audit_compares_labels_only_after_deriving_public_answer_sets():
    rows = [
        {
            "question": "Pick the item whose time is largest.",
            "state": _state([{"id": "A", "time": 3}, {"id": "B", "time": 9}]),
            "options": ["Item A.", "Item B."],
            "target": "Item B.",
            "split": "train",
        }
    ]
    report = audit_rows(rows)
    assert report["unique_target_matches"] == 1
    assert report["target_mismatch_rows"] == 0
    assert report["option_order_invariance_rows_checked"] == 1


def test_rejects_unsupported_wording_duplicate_options_and_missing_none_choice():
    state = _state([{"id": "A", "cost": 1, "risk": 10}])
    with pytest.raises(ValueError, match="unsupported question"):
        derive_public_answers("Pick any item.", state, ["Item A."])
    with pytest.raises(ValueError, match="duplicate normalized options"):
        derive_public_answers(
            "Pick the item whose cost is smallest.", state, ["Item A.", " item a. "]
        )
    with pytest.raises(ValueError, match="none option"):
        derive_public_answers(
            "Choose the cheapest item with risk no greater than 0; "
            "choose none if there is no qualifying item.",
            state,
            ["Item A."],
        )
