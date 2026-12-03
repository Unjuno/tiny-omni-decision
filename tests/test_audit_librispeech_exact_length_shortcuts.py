from __future__ import annotations

import pytest

from scripts.pretrained_reuse.audit_librispeech_exact_length_shortcuts import audit_split


def _row(sample_id: str, target: int, status: str, options: list[str]) -> dict:
    return {
        "sample_id": sample_id,
        "target_index": target,
        "target_text": options[target],
        "exact_wordcount_status": status,
        "options_by_condition": {"exact_wordcount_hard": options},
    }


def test_exact_length_audit_checks_target_and_position_and_length_heuristics() -> None:
    rows = [
        _row(
            "a",
            0,
            "EXACT_WORDCOUNT",
            ["a small cat", "a little dog", "a young bird", "a green frog"],
        ),
        _row(
            "b",
            1,
            "EXACT_WORDCOUNT",
            ["one red train", "one blue ship", "one fast car", "one tall tree"],
        ),
        _row(
            "c",
            2,
            "EXACT_WORDCOUNT",
            ["the new book", "the old house", "the last song", "the first game"],
        ),
        _row(
            "d",
            3,
            "EXACT_WORDCOUNT",
            ["we saw stars", "we heard bells", "we found shells", "we built towers"],
        ),
    ]

    result = audit_split(rows)

    assert result["rows"] == 4
    assert result["status_counts"] == {"EXACT_WORDCOUNT": 4}
    assert result["target_position_counts"] == {0: 1, 1: 1, 2: 1, 3: 1}
    assert result["target_option_mismatch_rows"] == 0
    assert result["exact_status_wordcount_mismatch_rows"] == 0
    assert result["target_position_majority_accuracy"] == 0.25
    assert result["length_only_expected_accuracy_uniform_tie_break"]["words_shortest"] == 0.25


def test_exact_length_audit_keeps_fallback_rows_visible() -> None:
    rows = [
        _row(
            "a",
            0,
            "EXACT_WORDCOUNT",
            ["a small cat", "a little dog", "a young bird", "a green frog"],
        ),
        _row(
            "b",
            1,
            "LEGACY_HARD_FALLBACK",
            ["one red train", "a long blue ship", "one fast car", "one tall tree"],
        ),
    ]

    result = audit_split(rows)

    assert result["status_counts"] == {
        "EXACT_WORDCOUNT": 1,
        "LEGACY_HARD_FALLBACK": 1,
    }
    assert result["exact_status_wordcount_mismatch_rows"] == 0


@pytest.mark.parametrize("rows", [[], [{"sample_id": "same"}, {"sample_id": "same"}]])
def test_exact_length_audit_rejects_empty_or_malformed_duplicate_rows(rows: list[dict]) -> None:
    with pytest.raises(ValueError):
        audit_split(rows)
