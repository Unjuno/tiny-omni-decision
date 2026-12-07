import json

import pytest

from scripts.pretrained_reuse.audit_binding_train_semantics import (
    audit_rows,
    derive_public_answer,
)


def _state():
    return json.dumps(
        {"color": "pink", "texture": "brick", "count": "10", "shape": "sphere"},
        separators=(",", ":"),
    )


def test_derives_question_specific_candidate_without_stored_target_metadata():
    options = ["The color is yellow.", "The count is 10.", "The color is pink."]
    result = derive_public_answer(
        "Which color appears on the objects?", _state(), options
    )
    assert result == ("color:pink", "The color is pink.")
    assert derive_public_answer(
        "Which color appears on the objects?", _state(), list(reversed(options))
    ) == result


def test_accepts_all_four_candidate_renderings():
    for option in (
        "color: pink",
        "The color is pink.",
        "Reported color: pink.",
        "pink is the observed color.",
    ):
        assert derive_public_answer(
            "Which color appears on the objects?", _state(), [option]
        ) == ("color:pink", option)


def test_rejects_unsupported_question_and_ambiguous_candidate_list():
    with pytest.raises(ValueError, match="unsupported question"):
        derive_public_answer("Which value?", _state(), ["The color is pink."])
    with pytest.raises(ValueError, match="duplicate semantic candidates"):
        derive_public_answer(
            "Which color appears on the objects?",
            _state(),
            ["The color is pink.", "color: pink"],
        )


def test_audit_derives_before_comparing_saved_target():
    options = ["The color is yellow.", "The color is pink."]
    row = {
        "split": "train",
        "question": "Which color appears on the objects?",
        "state": _state(),
        "options": options,
        "target": "The color is pink.",
        "target_id": "color:pink",
    }
    assert audit_rows([row])["target_matches"] == 1
    row["target"] = "The color is yellow."
    with pytest.raises(ValueError, match="stored target"):
        audit_rows([row])
