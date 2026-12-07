from __future__ import annotations

import pytest

from scripts.audit_crema_d_train_mode_target_difference import (
    summarize_train_rows,
    unbiased_squared_l2,
)


def test_unbiased_distance_is_invariant_to_code_order_and_retains_negative_values() -> None:
    counts = [2, 2, 0, 0, 0, 0]
    estimate = unbiased_squared_l2(counts, counts)
    reordered = unbiased_squared_l2([0, 2, 2, 0, 0, 0], [0, 2, 2, 0, 0, 0])
    assert estimate < 0
    assert reordered == pytest.approx(estimate)


def test_unbiased_distance_is_positive_for_separated_votes() -> None:
    assert unbiased_squared_l2([4, 0], [0, 4]) == pytest.approx(2.0)


def test_unbiased_distance_rejects_insufficient_support_or_misalignment() -> None:
    with pytest.raises(ValueError, match="at least two"):
        unbiased_squared_l2([1, 0], [2, 0])
    with pytest.raises(ValueError, match="aligned"):
        unbiased_squared_l2([2, 0], [1, 1, 0])


def test_summary_filters_groups_before_reading_labels_and_emits_only_aggregates() -> None:
    rows = []
    for clip in ("0001_clip-a", "0002_clip-b"):
        for raw_mode, label in (("1", "A"), ("2", "D"), ("3", "F")):
            for rater in ("r1", "r2"):
                rows.append(
                    {
                        "clipName": clip,
                        "queryType": raw_mode,
                        "respEmo": label,
                        "localid": rater,
                    }
                )
    rows.append({"clipName": "0099-held-out", "queryType": "bad", "respEmo": "bad"})

    result = summarize_train_rows(
        rows,
        {"0001", "0002"},
        bootstrap_repetitions=50,
        expected_clips=2,
    )
    assert result["train_clips_with_all_three_modes"] == 2
    assert result["train_response_rows"] == 12
    assert result["nontrain_rows_skipped_before_label_access"] == 1
    assert result["scope"]["nontrain_labels_or_rater_ids_accessed"] is False
    assert result["mode_pair_differences"]["voice_only__face_only"][
        "same_clip_shared_rater_count"
    ] == 4


def test_summary_rejects_duplicate_rater_clip_modality() -> None:
    row = {"clipName": "0001_clip-a", "queryType": "1", "respEmo": "A", "localid": "r1"}
    result = summarize_train_rows(
        [row, row],
        {"0001"},
        bootstrap_repetitions=2,
        expected_clips=1,
    )
    assert result["status"] == "BLOCKED_SOURCE_RESPONSE_DUPLICATES"
    assert result["duplicate_audit_aggregate_only"]["duplicate_keys"] == 1
    assert result["duplicate_audit_aggregate_only"]["exact_duplicate_rows"] == 1
    assert result["mode_target_difference"] == "NOT_COMPUTED"
    assert "0001_clip-a" not in str(result)


def test_summary_identifies_conflicting_repeat_without_emitting_raw_rows() -> None:
    first = {
        "clipName": "0001_clip-a",
        "queryType": "1",
        "respEmo": "A",
        "localid": "r1",
        "pos": "10",
    }
    repeated = {**first, "respEmo": "D", "pos": "20"}
    result = summarize_train_rows(
        [first, repeated],
        {"0001"},
        bootstrap_repetitions=2,
        expected_clips=1,
    )
    audit = result["duplicate_audit_aggregate_only"]
    assert audit["different_emotion_code_rows"] == 1
    assert audit["different_field__respEmo"] == 1
    assert "0001_clip-a" not in str(result)
    assert "localid" not in str(result)
