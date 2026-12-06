from __future__ import annotations

from scripts.pretrained_reuse.audit_snapshot_serengeti_fit_cohort_expert_overlap import (
    summarize_fit_overlap,
)


def test_fit_overlap_normalizes_species_and_excludes_impossible_event() -> None:
    cohort = {
        "folds": {
            "fit": {
                "unique_site_count": 2,
                "queries": [
                    {"event_id": "a"},
                    {"event_id": "a"},
                    {"event_id": "b"},
                ],
            }
        }
    }
    consensus = [
        {"CaptureEventID": "a", "Species": "Zebra", "Count": "2"},
        {"CaptureEventID": "a", "Species": "Lion", "Count": "1"},
        {"CaptureEventID": "b", "Species": "Zebra", "Count": "3"},
        {"CaptureEventID": "outside", "Species": "Lion", "Count": "1"},
    ]
    expert = [
        {"CaptureEventID": "a", "Species": "zebra", "Count": "2"},
        {"CaptureEventID": "a", "Species": "lion", "Count": "1"},
        {"CaptureEventID": "b", "Species": "impossible", "Count": ""},
        {"CaptureEventID": "outside", "Species": "other", "Count": "1"},
    ]

    result = summarize_fit_overlap(cohort, consensus, expert)

    assert result["scope"]["selected_fit_events"] == 2
    assert result["scope"]["publisher_validation_labels_analyzed"] is False
    assert result["species_set_agreement"]["comparable_events"] == 1
    assert result["species_set_agreement"]["exact_matches"] == 1
    assert result["count_bin_agreement"]["shared_species_event_pairs"] == 2
    assert result["count_bin_agreement"]["exact_matches"] == 2


def test_fit_overlap_returns_null_metrics_when_expert_rows_are_absent() -> None:
    cohort = {
        "folds": {
            "fit": {
                "unique_site_count": 1,
                "queries": [{"event_id": "a"}],
            }
        }
    }

    result = summarize_fit_overlap(cohort, [], [])

    assert result["species_set_agreement"]["fraction"] is None
    assert result["species_set_agreement"]["descriptive_wilson_95_interval"] is None
    assert result["count_bin_agreement"]["fraction"] is None
