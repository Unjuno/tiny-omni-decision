from __future__ import annotations

import csv
import json
from pathlib import Path

import scripts.pretrained_reuse.audit_snapshot_serengeti_fit_cohort_expert_overlap as audit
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


def test_run_audit_accepts_separately_pinned_scaleup_cohort(
    tmp_path: Path, monkeypatch
) -> None:
    cohort = tmp_path / "scaleup-cohort.json"
    cohort.write_text(
        json.dumps(
            {
                "folds": {
                    "fit": {
                        "unique_site_count": 1,
                        "queries": [{"event_id": "fit-event"}],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    consensus = tmp_path / "consensus.csv"
    expert = tmp_path / "expert.csv"
    for path, rows in (
        (consensus, [{"CaptureEventID": "fit-event", "Species": "zebra", "Count": "1"}]),
        (expert, [{"CaptureEventID": "fit-event", "Species": "zebra", "Count": "1"}]),
    ):
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["CaptureEventID", "Species", "Count"])
            writer.writeheader()
            writer.writerows(rows)

    hashes = {
        "scaleup-cohort.json": "a" * 64,
        "consensus.csv": audit.CONSENSUS_SHA256,
        "expert.csv": audit.GOLD_SHA256,
    }
    monkeypatch.setattr(audit, "sha256_file", lambda path: hashes[path.name])
    output = tmp_path / "scaleup-overlap.json"

    result = audit.run_audit(
        cohort,
        consensus,
        expert,
        output,
        expected_cohort_sha256="a" * 64,
        audit_id="snapshot-serengeti-scaleup-fit-expert-overlap-test",
    )

    assert result["audit_id"] == "snapshot-serengeti-scaleup-fit-expert-overlap-test"
    assert result["scope"]["selected_fit_events"] == 1
    assert result["species_set_agreement"]["exact_matches"] == 1
    assert json.loads(output.read_text(encoding="utf-8"))["input_sha256"][str(cohort)] == "a" * 64


def test_fit_overlap_compares_actual_presence_and_count_query_targets() -> None:
    cohort = {
        "folds": {
            "fit": {
                "unique_site_count": 1,
                "queries": [
                    {
                        "event_id": "a",
                        "site_id": "site-1",
                        "query_id": "fit:presence:zebra:a",
                        "task": "presence",
                        "species": "Zebra",
                        "target": "yes",
                    },
                    {
                        "event_id": "a",
                        "site_id": "site-1",
                        "query_id": "fit:count:zebra:a",
                        "task": "count",
                        "species": "zebra",
                        "target": "2",
                    },
                    {
                        "event_id": "b",
                        "site_id": "site-1",
                        "query_id": "fit:presence:lion:b",
                        "task": "presence",
                        "species": "lion",
                        "target": "no",
                    },
                    {
                        "event_id": "c",
                        "site_id": "site-1",
                        "query_id": "fit:presence:buffalo:c",
                        "task": "presence",
                        "species": "buffalo",
                        "target": "yes",
                    },
                ],
            }
        }
    }
    consensus = [
        {"CaptureEventID": "a", "Species": "zebra", "Count": "2"},
        {"CaptureEventID": "b", "Species": "other", "Count": "1"},
        {"CaptureEventID": "c", "Species": "buffalo", "Count": "3"},
    ]
    expert = [
        {"CaptureEventID": "a", "Species": "zebra", "Count": "3"},
        {"CaptureEventID": "b", "Species": "impossible", "Count": ""},
        {"CaptureEventID": "c", "Species": "impossible", "Count": ""},
    ]

    result = summarize_fit_overlap(cohort, consensus, expert)["task_target_agreement"]

    assert result["by_task"]["presence"]["compared_queries"] == 1
    assert result["by_task"]["presence"]["exact_matches"] == 1
    assert result["by_task"]["presence"]["compared_unique_events"] == 1
    assert result["by_task"]["presence"]["excluded_impossible_event_queries"] == 2
    assert result["by_task"]["count"]["compared_queries"] == 1
    assert result["by_task"]["count"]["compared_unique_events"] == 1
    assert result["by_task"]["count"]["mismatches"] == 1
    assert result["mismatch_queries"] == [
        {
            "query_id": "fit:count:zebra:a",
            "task": "count",
            "species": "zebra",
            "cohort_target": "2",
            "expert_target": "3",
        }
    ]
