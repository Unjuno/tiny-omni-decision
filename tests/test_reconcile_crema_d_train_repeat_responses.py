from __future__ import annotations

import csv
import io
import json

from scripts.reconcile_crema_d_train_repeat_responses import _train_rows, reconcile


def _csv_bytes(rows: list[dict[str, str]]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer,
        fieldnames=[
            "localid",
            "clipName",
            "queryType",
            "sessionNums",
            "pos",
            "questNum",
            "respEmo",
        ],
    )
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode()


def test_train_filter_precedes_response_field_access() -> None:
    rows = [
        {
            "localid": "P1",
            "clipName": "1001_DFA_ANG_XX",
            "queryType": "1",
            "sessionNums": "1",
            "pos": "2",
            "questNum": "3",
            "respEmo": "ANG",
        },
        {
            "localid": "SECRET",
            "clipName": "9001_DFA_ANG_XX",
            "queryType": "invalid",
            "sessionNums": "",
            "pos": "",
            "questNum": "",
            "respEmo": "SECRET",
        },
        {
            "localid": "SECRET",
            "clipName": "",
            "queryType": "invalid",
            "sessionNums": "",
            "pos": "",
            "questNum": "",
            "respEmo": "SECRET",
        },
    ]

    keyed, train_count, nontrain_count, ungrouped_count = _train_rows(_csv_bytes(rows), {"1001"})

    assert train_count == 1
    assert nontrain_count == 1
    assert ungrouped_count == 1
    assert len(keyed) == 1
    assert sum(map(len, keyed.values())) == 1


def test_reconcile_reports_aggregate_first_position_correspondence_only() -> None:
    key_a = ("P1", "1001_DFA_ANG_XX", "1")
    key_b = ("P2", "1002_DFA_ANG_XX", "1")
    clean = {
        key_a: [("1", "10", "3", "ANG"), ("1", "20", "3", "ANG")],
        key_b: [("2", "30", "4", "SAD"), ("2", "40", "4", "HAP")],
    }
    repeats = {
        key_a: clean[key_a] + [("1", "25", "3", "ANG")],
        key_b: clean[key_b],
    }

    result = reconcile(clean, repeats)

    assert result["duplicate_keys"] == 2
    assert (
        result["aggregate_counts"]["clean_rows_all_match_repeat_inclusive_positions_and_codes"] == 2
    )
    assert result["aggregate_counts"]["first_position_code_matches_repeat_inclusive_file"] == 2
    assert result["aggregate_counts"]["clean_keys_where_later_repeat_has_a_different_code"] == 1
    assert result["raw_row_identifiers_or_codes_emitted"] is False
    assert result["rows_selected_or_removed"] is False
    serialized = json.dumps(result, sort_keys=True)
    assert "P1" not in serialized
    assert "ANG" not in serialized
    assert "1001_DFA_ANG_XX" not in serialized
