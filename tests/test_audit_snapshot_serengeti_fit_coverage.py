import pytest

from scripts.pretrained_reuse.audit_snapshot_serengeti_fit_coverage import summarize_fit_coverage


def test_fit_coverage_uses_only_selected_species_and_reports_bin_skew():
    cohort = {
        "selected_species_from_fit_sites_only": ["zebra"],
        "folds": {
            "fit": {
                "unique_events": 2,
                "queries": [
                    {"task": "count", "species": "zebra", "target": "1"},
                    {"task": "count", "species": "zebra", "target": "5"},
                    {"task": "presence", "species": "zebra", "target": "yes"},
                ],
            }
        },
    }
    support = {
        "eligibility": {"eligible_events": 10},
        "species_support": {"zebra": {}, "lion": {}},
        "species_count_bin_support": {
            "zebra|1": {"species_events": 6, "lila_count_agrees": 5},
            "zebra|5": {"species_events": 2, "lila_count_agrees": 2},
            "lion|1": {"species_events": 100, "lila_count_agrees": 100},
        },
    }

    result = summarize_fit_coverage(cohort, support)

    assert result["event_coverage"]["fraction"] == 0.2
    assert result["count_query_coverage"]["fraction"] == 2 / 7
    assert result["scope"]["source_species_total"] == 2
    assert result["count_query_coverage"]["by_count_bin"]["5"][
        "coverage_of_available_rows"
    ] == 0.5
    assert result["count_query_coverage"]["by_count_bin"]["51+"][
        "selected_count_queries"
    ] == 0
    assert result["scope"]["sealed_audit_used"] is False


def test_fit_coverage_rejects_empty_selected_count_data():
    cohort = {
        "selected_species_from_fit_sites_only": ["zebra"],
        "folds": {"fit": {"unique_events": 1, "queries": []}},
    }
    support = {
        "eligibility": {"eligible_events": 1},
        "species_support": {"zebra": {}},
        "species_count_bin_support": {
            "zebra|1": {"species_events": 1, "lila_count_agrees": 1}
        },
    }

    with pytest.raises(ValueError, match="empty"):
        summarize_fit_coverage(cohort, support)
