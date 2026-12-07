from __future__ import annotations

import pytest

from scripts.audit_crema_d_first_response_mode_targets import (
    canonicalize_clean_groups,
    summarize_first_response_targets,
)


def test_first_source_position_is_used_for_conflicting_duplicate() -> None:
    key = ("r1", "0001_clip-a", "1")
    later = ("session-1", "20", "2", "D")
    first = ("session-1", "10", "1", "A")
    clean = {key: [later, first]}
    repeat = {key: [first, later]}

    votes, audit = canonicalize_clean_groups(clean, repeat)

    assert votes[("0001_clip-a", "voice_only")] == {"A": 1}
    assert audit == {
        "clean_duplicate_keys": 1,
        "extra_rows_not_used_as_target_votes": 1,
        "duplicate_keys_with_conflicting_codes": 1,
        "duplicate_keys_verified_against_repeat_inclusive_source": 1,
        "first_source_position_used_for_each_duplicate_key": True,
    }


def test_first_response_summary_emits_only_aggregates() -> None:
    clean = {}
    repeat = {}
    for actor in ("0001", "0002"):
        for clip_index in range(3):
            clip = f"{actor}_clip-{clip_index}"
            for rater_index in range(2):
                for raw_mode, code in (("1", "A"), ("2", "D"), ("3", "F")):
                    key = (f"r-{actor}-{clip_index}-{rater_index}-{raw_mode}", clip, raw_mode)
                    row = (f"s-{actor}", str(clip_index + 1), "1", code)
                    clean[key] = [row]
                    repeat[key] = [row]

    result = summarize_first_response_targets(
        clean,
        repeat,
        train_actor_ids={"0001", "0002"},
        bootstrap_repetitions=20,
        expected_clips=6,
    )

    assert result["train_clips_with_all_three_modes"] == 6
    assert result["target_votes_after_first_response_rule"] == 36
    assert result["scope"]["validation_evaluation_or_sealed_audit_labels_accessed"] is False
    assert result["mode_pair_differences"]["voice_only__face_only"][
        "actor_bootstrap_repetitions"
    ] == 20
    assert "0001_clip-0" not in str(result)
    assert "r-0001" not in str(result)


@pytest.mark.parametrize(
    "values,raw_values,message",
    [
        (
            [("session-1", "10", "1", "A"), ("session-2", "20", "2", "D")],
            [("session-1", "10", "1", "A"), ("session-2", "20", "2", "D")],
            "cross sessions",
        ),
        (
            [("session-1", "10", "1", "A"), ("session-1", "10", "2", "D")],
            [("session-1", "10", "1", "A"), ("session-1", "10", "2", "D")],
            "tied source positions",
        ),
        (
            [("session-1", "10", "1", "A"), ("session-1", "20", "2", "D")],
            [("session-1", "10", "1", "A")],
            "do not match",
        ),
    ],
)
def test_ambiguous_or_unmatched_duplicate_fails_closed(
    values: list[tuple[str, str, str, str]],
    raw_values: list[tuple[str, str, str, str]],
    message: str,
) -> None:
    key = ("r1", "0001_clip-a", "1")
    with pytest.raises(ValueError, match=message):
        canonicalize_clean_groups({key: values}, {key: raw_values})
