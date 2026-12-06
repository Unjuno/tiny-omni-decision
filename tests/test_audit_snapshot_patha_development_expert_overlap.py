from __future__ import annotations

import math

import pytest

from scripts.pretrained_reuse.audit_snapshot_patha_development_expert_overlap import (
    _normalize_species,
    summarize_rows,
    validate_full_event_coverage,
)


def test_summarize_rows_reports_paired_expert_and_consensus_metrics() -> None:
    rows = [
        {
            "species": "zebra",
            "site_id": "A",
            "expert_target": True,
            "consensus_target": False,
            "yes_probability": 0.8,
        },
        {
            "species": "zebra",
            "site_id": "B",
            "expert_target": False,
            "consensus_target": False,
            "yes_probability": 0.2,
        },
    ]

    result = summarize_rows(rows)["zebra"]

    assert result == {
        "n": 2,
        "site_count": 2,
        "accuracy_vs_expert": 1.0,
        "accuracy_vs_consensus": 0.5,
        "expert_consensus_disagreements": 1,
        "mean_brier_vs_expert": pytest.approx(0.04),
        "mean_nll_vs_expert": pytest.approx(-math.log(0.8)),
    }


def test_summarize_rows_rejects_empty_or_invalid_probability() -> None:
    with pytest.raises(ValueError, match="no expert-overlap"):
        summarize_rows([])

    with pytest.raises(ValueError, match="invalid yes probability"):
        summarize_rows(
            [
                {
                    "species": "zebra",
                    "site_id": "A",
                    "expert_target": True,
                    "consensus_target": True,
                    "yes_probability": float("nan"),
                }
            ]
        )


def test_species_normalization_handles_source_casing_and_rejects_empty() -> None:
    assert _normalize_species("gazelleGrants") == "gazellegrants"
    with pytest.raises(ValueError, match="empty species"):
        _normalize_species("  ")


def test_full_event_coverage_rejects_missing_or_unexpected_events() -> None:
    validate_full_event_coverage({"event-a", "event-b"}, {"event-a", "event-b"})

    with pytest.raises(ValueError, match="full frozen development event set"):
        validate_full_event_coverage({"event-a"}, {"event-a", "event-b"})
