from __future__ import annotations

import json

import pytest

from scripts.audit_crema_d_train_mode_targets_first_response import (
    first_response_rows,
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
