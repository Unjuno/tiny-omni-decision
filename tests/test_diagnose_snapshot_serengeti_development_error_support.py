from __future__ import annotations

import pytest

from scripts.pretrained_reuse.diagnose_snapshot_serengeti_development_error_support import (
    summarize_error_support,
)


def test_error_support_uses_species_votes_and_negative_event_effort_proxy() -> None:
    queries = [
        {
            "query_id": "p1",
            "event_id": "a",
            "task": "presence",
            "species": "zebra",
            "site_id": "site-a",
        },
        {
            "query_id": "p2",
            "event_id": "b",
            "task": "presence",
            "species": "zebra",
            "site_id": "site-b",
        },
        {
            "query_id": "c1",
            "event_id": "a",
            "task": "count",
            "species": "zebra",
            "site_id": "site-a",
        },
    ]
    metadata = [
        {
            "CaptureEventID": "a",
            "Species": "Zebra",
            "NumImages": "2",
            "NumClassifications": "12",
            "NumVotes": "9",
            "Count": "1",
        },
        {
            "CaptureEventID": "b",
            "Species": "Lion",
            "NumImages": "3",
            "NumClassifications": "16",
            "NumVotes": "12",
            "Count": "2",
        },
    ]
    predictions = {
        "presence": [
            {
                "query_id": "p1",
                "target": "yes",
                "prediction": "yes",
                "options": ["no", "yes"],
                "probabilities": [0.1, 0.9],
            },
            {
                "query_id": "p2",
                "target": "no",
                "prediction": "no",
                "options": ["no", "yes"],
                "probabilities": [0.6, 0.4],
            },
        ],
        "count": [
            {
                "query_id": "c1",
                "target": "1",
                "prediction": "1",
                "options": ["1", "2"],
                "probabilities": [0.8, 0.2],
            }
        ],
    }

    result = summarize_error_support(predictions, queries, metadata)

    presence = result["by_arm_and_task"]["presence"]["presence"]
    assert presence["by_target_species_vote_support"]["<10"]["n"] == 1
    assert presence["by_target_species_vote_support"]["event_classifications_15+"]["n"] == 1
    assert presence["queries_without_target_species_vote_record"] == 1
    assert presence["by_species"]["zebra"]["n"] == 2
    assert presence["by_site"]["site-a"]["n"] == 1
    assert presence["predicted_option_counts"] == {"no": 1, "yes": 1}
    count = result["by_arm_and_task"]["count"]["count"]
    assert count["by_event_image_count"]["1-2"]["n"] == 1
    assert count["by_target_species_vote_support"]["<10"]["accuracy"] == 1.0
    assert count["by_target_or_count_bin"]["1"]["n"] == 1
    assert count["target_counts_by_species"]["zebra"] == {"1": 1}


def test_error_support_fails_when_prediction_ids_do_not_match_frozen_task_ids() -> None:
    query = {
        "query_id": "expected",
        "event_id": "a",
        "task": "count",
        "species": "zebra",
        "site_id": "site-a",
    }
    metadata = [
        {
            "CaptureEventID": "a",
            "Species": "zebra",
            "NumImages": "1",
            "NumClassifications": "10",
            "NumVotes": "8",
            "Count": "1",
        }
    ]
    bad_predictions = {
        "count": [
            {
                "query_id": "unexpected",
                "target": "1",
                "prediction": "1",
                "options": ["1", "2"],
                "probabilities": [0.9, 0.1],
            }
        ]
    }

    with pytest.raises(ValueError, match="unknown development query ID"):
        summarize_error_support(bad_predictions, [query], metadata)
