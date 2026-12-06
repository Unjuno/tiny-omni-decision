from __future__ import annotations

import pytest

from scripts.audit_ami_visibility_by_source import summarize_visibility


def test_visibility_is_grouped_by_source_and_parent_set_without_dropping_rows() -> None:
    review = {
        "counts_by_meeting": {
            "ES2003a": {"clear": 3, "limited": 1},
            "ES2011a": {"clear": 2, "no_clear_person": 1},
            "TS3004a": {"clear": 1, "no_clear_person": 2},
        },
        "review_date": "2026-10-21",
        "review_scope": "three sparse frames",
        "reviewer": "one reviewer",
    }
    preflight = {
        "meetings": {
            "ES2003a": {"parent_set": "ES2003", "partition": "development"},
            "ES2011a": {"parent_set": "ES2011", "partition": "development"},
            "TS3004a": {"parent_set": "TS3004", "partition": "development"},
        }
    }

    result = summarize_visibility(review, preflight)

    assert result["groups_by_source"]["ES"]["parent_set_count"] == 2
    assert result["groups_by_source"]["ES"]["total"] == 7
    assert result["groups_by_source"]["ES"]["clear"] == 5
    assert result["groups_by_source"]["ES"]["limited"] == 1
    assert result["groups_by_source"]["ES"]["no_clear_person"] == 1
    assert result["groups_by_source"]["TS"]["total"] == 3
    assert result["by_parent_set"]["ES2003"]["total"] == 4
    assert "not a sample filter" in result["limitations"][-1]


def test_visibility_rejects_review_rows_missing_from_pinned_preflight() -> None:
    with pytest.raises(ValueError, match="missing from preflight"):
        summarize_visibility(
            {"counts_by_meeting": {"ES2003a": {"clear": 1}}},
            {"meetings": {}},
        )


def test_visibility_rejects_unknown_labels() -> None:
    with pytest.raises(ValueError, match="unknown visibility labels"):
        summarize_visibility(
            {"counts_by_meeting": {"ES2003a": {"guessed": 1}}},
            {"meetings": {"ES2003a": {"parent_set": "ES2003", "partition": "development"}}},
        )
