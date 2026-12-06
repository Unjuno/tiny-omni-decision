from scripts.pretrained_reuse.audit_snapshot_serengeti_fit_site_expert_coverage import (
    _parse_fit_consensus_rows,
    summarize_fit_site_coverage,
)


def test_fit_site_coverage_keeps_expert_support_states_separate() -> None:
    events = {
        "e1": {"site": "A", "species": {"buffalo"}, "counts": {"buffalo": "1"}},
        "e2": {"site": "B", "species": {"buffalo"}, "counts": {"buffalo": "2"}},
        "e3": {"site": "C", "species": {"buffalo"}, "counts": {"buffalo": "1"}},
        "e4": {"site": "A", "species": {"buffalo"}, "counts": {"buffalo": "11-50"}},
        "e5": {"site": "B", "species": {"zebra"}, "counts": {"zebra": "1"}},
    }
    paths = {event_id: {f"{event_id}.jpg"} for event_id in events}
    species = {event_id: row["species"] for event_id, row in events.items()}
    counts = {
        "e1": {"buffalo": "1"},
        "e2": {"buffalo": "3"},  # Excluded from selected count queries.
        "e3": {"buffalo": "1"},
        "e4": {"buffalo": "11-50"},
        "e5": {"zebra": "1"},
    }
    selected_queries = [
        {
            "task": "presence",
            "event_id": "e1",
            "site_id": "A",
            "species": "buffalo",
            "target": "yes",
            "query_id": "p1",
        },
        {
            "task": "count",
            "event_id": "e1",
            "site_id": "A",
            "species": "buffalo",
            "target": "1",
            "query_id": "c1",
        },
        {
            "task": "presence",
            "event_id": "e2",
            "site_id": "B",
            "species": "buffalo",
            "target": "yes",
            "query_id": "p2",
        },
        {
            "task": "presence",
            "event_id": "e5",
            "site_id": "B",
            "species": "zebra",
            "target": "yes",
            "query_id": "p3",
        },
    ]
    expert = {
        "e1": {"buffalo": "1"},
        "e2": {"buffalo": "3"},
        "e4": {"impossible": "1"},
        "e5": {"giraffe": "2"},
    }

    result = summarize_fit_site_coverage(
        events=events,
        source_paths=paths,
        lila_species=species,
        lila_counts=counts,
        lila_paths=paths,
        fit_sites={"A", "B", "C"},
        selected_queries=selected_queries,
        expert=expert,
    )

    summary = result["fit_population"]
    assert summary["eligible_events"] == 5
    assert summary["eligible_species_event_pairs_for_selected_species"] == 5
    assert summary["selected_positive_species_event_pairs"] == 3
    assert summary["selected_positive_events"] == 3
    assert summary["selected_count_query_pairs"] == 1
    assert summary["expert_comparable_pairs"] == 2
    assert summary["expert_exact_pairs"] == 1
    assert summary["expert_source_events"] == 4
    assert summary["expert_impossible_events"] == 1

    buffalo_one = result["by_species_source_count_bin"]["buffalo|1"]
    assert buffalo_one["eligible_events"] == 2
    assert buffalo_one["eligible_site_count"] == 2
    assert buffalo_one["expert_comparable_events"] == 1
    assert buffalo_one["expert_exact_events"] == 1
    assert buffalo_one["expert_event_missing_events"] == 1

    buffalo_two = result["by_species_source_count_bin"]["buffalo|2"]
    assert buffalo_two["expert_mismatch_events"] == 1
    assert buffalo_two["expert_confusion_pairs"] == {"2 -> 3": 1}

    buffalo_high = result["by_species_source_count_bin"]["buffalo|11-50"]
    assert buffalo_high["expert_impossible_events"] == 1
    zebra_one = result["by_species_source_count_bin"]["zebra|1"]
    assert zebra_one["expert_species_absent_events"] == 1
    assert result["scope"]["development_sites_read"] is False
    assert result["scope"]["sealed_audit_read"] is False
    assert result["scope"]["media_opened"] is False


def test_fit_site_coverage_rejects_queries_outside_eligible_fit_sites() -> None:
    try:
        summarize_fit_site_coverage(
            events={"e1": {"site": "A", "species": {"buffalo"}, "counts": {"buffalo": "1"}}},
            source_paths={"e1": {"e1.jpg"}},
            lila_species={"e1": {"buffalo"}},
            lila_counts={"e1": {"buffalo": "1"}},
            lila_paths={"e1": {"e1.jpg"}},
            fit_sites={"A"},
            selected_queries=[
                {
                    "task": "presence",
                    "event_id": "e2",
                    "site_id": "A",
                    "species": "buffalo",
                    "target": "yes",
                    "query_id": "p2",
                }
            ],
            expert={},
        )
    except ValueError as exc:
        assert "outside eligible fit sites" in str(exc)
    else:
        raise AssertionError("query from a non-eligible event must be rejected")


def test_fit_site_coverage_marks_unobserved_bins_unknown() -> None:
    result = summarize_fit_site_coverage(
        events={"e1": {"site": "A", "species": {"buffalo"}, "counts": {"buffalo": "1"}}},
        source_paths={"e1": {"e1.jpg"}},
        lila_species={"e1": {"buffalo"}},
        lila_counts={"e1": {"buffalo": "1"}},
        lila_paths={"e1": {"e1.jpg"}},
        fit_sites={"A"},
        selected_queries=[],
        expert={},
    )

    unobserved = result["by_species_source_count_bin"]["buffalo|51+"]
    assert unobserved["eligible_events"] == 0
    assert unobserved["expert_comparable_events"] == 0
    assert unobserved["expert_exact_fraction"] is None
    assert unobserved["expert_coverage_status"] == "NO_ELIGIBLE_TRAIN_ROWS"

    unreviewed = result["by_species_source_count_bin"]["buffalo|1"]
    assert unreviewed["eligible_events"] == 1
    assert unreviewed["expert_comparable_events"] == 0
    assert unreviewed["expert_exact_fraction"] is None
    assert unreviewed["expert_coverage_status"] == "NO_COMPARABLE_EXPERT_RECORDS"


def test_consensus_parser_skips_nonfit_labels_before_accessing_them() -> None:
    rows = [
        {
            "SiteID": "FIT",
            "CaptureEventID": "fit-event",
            "Species": "buffalo",
            "Count": "1",
            "NumImages": "3",
        },
        {"SiteID": "DEV", "CaptureEventID": "dev-event"},
    ]

    parsed = _parse_fit_consensus_rows(rows, {"FIT"})

    assert set(parsed) == {"fit-event"}
    assert parsed["fit-event"]["counts"] == {"buffalo": "1"}
