from __future__ import annotations

import pytest

from scripts.audit_snapshot_serengeti_search_effort import summarize_search_effort


def test_summary_groups_operation_intervals_by_site_and_counts_overlap() -> None:
    rows = [
        {"Site ID": "A", "Start date": "2020-01-01", "End date": "2020-01-10"},
        {"Site ID": "A", "Start date": "2020-02-01", "End date": "2020-02-05"},
        {"Site ID": "B", "Start date": "2020-01-05", "End date": "2020-01-15"},
        {"Site ID": "C", "Start date": "2021-01-01", "End date": "2021-01-10"},
    ]

    result = summarize_search_effort(rows)

    assert result["interval_rows"] == 4
    assert result["unique_site_ids"] == 3
    assert result["intervals_per_site"] == {1: 2, 2: 1}
    assert result["intervals_shorter_than_7_days"] == 1
    assert result["site_pairs_with_any_temporal_overlap"] == 1
    assert result["possible_site_pairs"] == 3
    assert result["labels_or_media_read"] is False


def test_summary_rejects_missing_site_and_reversed_dates() -> None:
    with pytest.raises(ValueError, match="Site ID"):
        summarize_search_effort(
            [{"Site ID": "", "Start date": "2020-01-01", "End date": "2020-01-02"}]
        )
    with pytest.raises(ValueError, match="precedes"):
        summarize_search_effort(
            [{"Site ID": "A", "Start date": "2020-01-03", "End date": "2020-01-02"}]
        )


def test_summary_rejects_empty_source() -> None:
    with pytest.raises(ValueError, match="at least one"):
        summarize_search_effort([])
