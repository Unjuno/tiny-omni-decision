from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.pretrained_reuse.analyze_librispeech_hard_negative_length_sensitivity import (
    select_length_matched_indices,
)

ROOT = Path(__file__).resolve().parents[1]


def _example(sample_id: str, random: list[str], hard: list[str]) -> dict[str, object]:
    return {
        "id": sample_id,
        "options_by_condition": {
            "random_distractors": random,
            "hard_distractors": hard,
        },
    }


def test_length_filter_keeps_only_paired_rows_with_all_options_under_cap() -> None:
    examples = [
        _example("keep", ["a", "b", "c", "d"], ["e", "f", "g", "h"]),
        _example("drop-random", ["a", "b", "c", "long"], ["e", "f", "g", "h"]),
        _example("drop-hard", ["a", "b", "c", "d"], ["e", "f", "g", "long"]),
    ]
    token_lengths = {key: 5 for key in "abcdefgh"} | {"long": 9}

    included, excluded = select_length_matched_indices(examples, token_lengths, max_tokens=8)

    assert included == [0]
    assert excluded == [1, 2]


def test_length_filter_fails_closed_on_missing_option_length() -> None:
    examples = [_example("one", ["a", "b", "c", "d"], ["e", "f", "g", "h"])]

    with pytest.raises(ValueError, match="token lengths are missing"):
        select_length_matched_indices(examples, {"a": 1}, max_tokens=8)


def test_length_filter_requires_positive_cap_and_nonempty_result() -> None:
    examples = [_example("one", ["a", "b", "c", "d"], ["e", "f", "g", "h"])]
    token_lengths = dict.fromkeys("abcdefgh", 9)

    with pytest.raises(ValueError, match="max_tokens must be positive"):
        select_length_matched_indices(examples, token_lengths, max_tokens=0)
    with pytest.raises(ValueError, match="no paired examples remain"):
        select_length_matched_indices(examples, token_lengths, max_tokens=8)


def test_result_receipt_keeps_original_evaluation_and_limits_claims() -> None:
    path = (
        ROOT
        / "manifests/pretrained_reuse/"
        "librispeech-other500-hardneg-length-sensitivity-20261209.json"
    )
    manifest = json.loads(path.read_text(encoding="utf-8"))

    assert manifest["status"] == "complete_posthoc_saved_prediction_sensitivity"
    assert manifest["analysis"]["inference_performed"] is False
    assert manifest["analysis"]["sealed_audit_accessed"] is False
    assert manifest["selection"]["full_examples"] == 352
    assert manifest["selection"]["retained_paired_examples"] == 339
    assert manifest["selection"]["excluded_examples"] == 13
    assert manifest["paired_bootstrap_hard_minus_random"]["donor_graph_connected"] is True
    assert manifest["paired_bootstrap_hard_minus_random"][
        "generalization_to_new_choice_banks"
    ] is False
