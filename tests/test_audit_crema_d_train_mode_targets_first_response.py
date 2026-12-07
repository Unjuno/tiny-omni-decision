from __future__ import annotations

import json

import pytest

from scripts.audit_crema_d_train_mode_targets_first_response import (
    first_response_rows,
    summarize_modes,
)


def _row(
    *,
    actor: str = "1001",
    participant: str = "rater-1",
    clip: str = "DFA_ANG_XX",
    mode: str = "1",
    session: str = "7",
    pos: str = "10",
    label: str = "A",
) -> dict[str, str]:
    return {
        "clipName": f"{actor}_{clip}",
        "queryType": mode,
        "localid": participant,
        "sessionNums": session,
        "pos": pos,
        "respEmo": label,
    }


def test_first_response_is_selected_by_source_position_and_later_label_is_counted() -> None:
    rows = [_row(pos="20", label="S"), _row(pos="10", label="A")]

    selected, summary, actors = first_response_rows(rows, {"1001"})

    assert len(selected) == 1
    assert selected[0]["pos"] == "10"
    assert selected[0]["respEmo"] == "A"
    assert actors == {"1001"}
    assert summary["duplicate_rater_clip_mode_keys"] == 1
    assert summary["later_repeat_rows_excluded_from_main_vote_target"] == 1
    assert summary["keys_with_later_response_code_different_from_first"] == 1
    assert summary["raw_ids_or_labels_emitted"] is False
    assert "1001_DFA_ANG_XX" not in json.dumps(summary)
    assert '"A"' not in json.dumps(summary)


def test_first_response_fails_closed_when_same_key_crosses_sessions() -> None:
    rows = [_row(pos="10", session="7"), _row(pos="1", session="8")]

    with pytest.raises(ValueError, match="across sessions"):
        first_response_rows(rows, {"1001"})


def test_nontrain_rater_and_label_are_not_inspected() -> None:
    rows = [_row(actor="9001", participant="", mode="bad", label="SECRET")]

    selected, summary, actors = first_response_rows(rows, {"1001"})

    assert selected == []
    assert summary["nontrain_rows_skipped_before_rater_or_label_access"] == 1
    assert summary["train_rows_before_repeat_resolution"] == 0
    assert actors == set()


def test_vote_agreement_metrics_report_clip_level_ambiguity() -> None:
    rows: list[dict[str, str]] = []
    # Clip one has a tied two-way plurality in every mode. Clip two is unanimous.
    for actor, clip_name, labels in (
        ("1001", "DFA_ANG_XX", ("A", "S")),
        ("1002", "DFA_HAP_XX", ("H", "H")),
    ):
        for mode_index, mode in enumerate(("1", "2", "3")):
            for rater_index, label in enumerate(labels):
                rows.append(
                    _row(
                        actor=actor,
                        clip=clip_name,
                        participant=f"rater-{mode_index}-{rater_index}",
                        mode=mode,
                        pos=str(10 + len(rows)),
                        label=label,
                    )
                )

    result = summarize_modes(
        rows,
        {"1001", "1002"},
        bootstrap_repetitions=20,
        expected_clips=2,
    )

    agreement = result["annotator_agreement_per_clip_mode"]
    assert agreement["voice_only"]["clips_with_tied_plurality"] == 1
    assert agreement["voice_only"]["clips_with_unique_plurality"] == 1
    assert agreement["voice_only"]["unanimous_clips"] == 1
    assert agreement["voice_only"]["clips_with_majority_vote_share_at_least_0_70"] == 1
    assert agreement["voice_only"]["mean_majority_vote_share_clip_macro"] == 0.75
    assert agreement["voice_only"]["mean_normalized_vote_entropy"] == pytest.approx(
        0.5 / 2.584962500721156
    )
    assert agreement["voice_only"]["nominal_krippendorff_alpha"] == pytest.approx(0.4)
