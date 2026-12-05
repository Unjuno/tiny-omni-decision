import pytest

from scripts.pretrained_reuse import audit_snapshot_serengeti_lila_index as audit


def _fixture_data():
    return {
        "info": {"version": "2.0", "description": "season"},
        "categories": [
            {"id": 0, "name": "empty"},
            {"id": 1, "name": "zebra"},
            {"id": 2, "name": "human"},
        ],
        "images": [
            {
                "id": "S1/A1/a.jpg",
                "file_name": "S1/A1/a.jpg",
                "seq_id": "seq1",
                "location": "A1",
            },
            {
                "id": "S1/B1/b.jpg",
                "file_name": "S1/B1/b.jpg",
                "seq_id": "seq2",
                "location": "B1",
            },
            {
                "id": "S1/A1/c.jpg",
                "file_name": "S1/A1/c.jpg",
                "seq_id": "seq3",
                "location": "A1",
            },
        ],
        "annotations": [
            {
                "seq_id": "seq1",
                "sequence_level_annotation": True,
                "subject_id": "event1",
                "category_id": 1,
                "image_id": "S1/A1/a.jpg",
                "location": "A1",
                "count": "2",
                "standing": 0.5,
                "resting": 0.0,
                "moving": 0.5,
                "eating": 0.0,
                "interacting": 0.0,
                "young_present": 0.0,
            },
            {
                "seq_id": "seq2",
                "sequence_level_annotation": True,
                "subject_id": "event2",
                "category_id": 2,
                "image_id": "S1/B1/b.jpg",
                "location": "B1",
                "count": "1",
                "standing": 0.0,
                "resting": 0.0,
                "moving": 1.0,
                "eating": 0.0,
                "interacting": 0.0,
                "young_present": 0.0,
            },
            {
                "seq_id": "seq3",
                "sequence_level_annotation": True,
                "subject_id": "empty1",
                "category_id": 0,
                "image_id": "S1/A1/c.jpg",
                "location": "A1",
                "count": None,
                "standing": None,
                "resting": None,
                "moving": None,
                "eating": None,
                "interacting": None,
                "young_present": None,
            },
        ],
    }


def test_lila_sequence_rows_respect_site_split_and_keep_human_metadata_separate():
    result = audit._audit_season(
        _fixture_data(),
        "S01.zip",
        {"A1"},
        {"B1"},
        {
            "event1": {
                "site": "A1",
                "species": {"zebra"},
                "species_targets": {
                    "zebra": {
                        "count": "2",
                        "behaviors": {
                            "standing": "0.5",
                            "resting": "0.0",
                            "moving": "0.5",
                            "eating": "0.0",
                            "interacting": "0.0",
                            "young_present": "0.0",
                        },
                    }
                },
            },
            "event2": {
                "site": "B1",
                "species": {"human"},
                "species_targets": {
                    "human": {
                        "count": "1",
                        "behaviors": {
                            "standing": "0.0",
                            "resting": "0.0",
                            "moving": "1.0",
                            "eating": "0.0",
                            "interacting": "0.0",
                            "young_present": "0.0",
                        },
                    }
                },
            },
        },
        {
            "event1": {"S1/A1/a.jpg"},
            "event2": {"S1/B1/b.jpg"},
        },
    )
    assert result["split"]["train"]["sequences"] == 2
    assert result["split"]["validation"]["sequences"] == 1
    assert result["human_labeled_sequences_in_metadata"] == 1
    assert result["unmatched_empty_only_subject_ids"] == 1
    assert result["unmatched_subject_ids_with_nonempty_category"] == 0
    assert result["split"]["train"]["count_bins"] == {"2": 1}
    assert result["source_event_species_set_match"]["train"] == {
        "exact_matches": 1,
        "mismatches": 0,
        "compared": 1,
    }
    assert result["source_event_species_set_match"]["validation"]["exact_matches"] == 1
    assert result["human_excluded_source_event_species_set_match"]["validation"]["compared"] == 0
    assert result["targets_on_exact_species_set_events"]["train"]["count"] == {
        "compared": 1,
        "exact_matches": 1,
        "missing_lila_value": 0,
    }
    assert result["targets_on_exact_species_set_events"]["train"]["standing"] == {
        "compared": 1,
        "within_0_005": 1,
        "missing_lila_value": 0,
        "absolute_error_sum": 0.0,
    }
    assert result["targets_on_human_excluded_exact_species_set_events"]["train"]["count"][
        "exact_matches"
    ] == 1
    assert result["targets_on_human_excluded_exact_species_set_events"]["validation"][
        "count"
    ]["compared"] == 0
    assert result["source_event_image_path_crosswalk"] == {
        "all_source_consensus_ids": {
            "train": {
                "exact_path_set_matches": 1,
                "path_set_mismatches": 0,
                "missing_from_source_image_index": 0,
            },
            "validation": {
                "exact_path_set_matches": 1,
                "path_set_mismatches": 0,
                "missing_from_source_image_index": 0,
            },
        },
        "human_excluded": {
            "train": {
                "exact_path_set_matches": 1,
                "path_set_mismatches": 0,
                "missing_from_source_image_index": 0,
            },
            "validation": {
                "exact_path_set_matches": 0,
                "path_set_mismatches": 0,
                "missing_from_source_image_index": 0,
            },
        },
        "path_mismatch_examples": [],
    }
    assert result["_subject_splits"] == {
        "event1": "train",
        "event2": "validation",
        "empty1": "train",
    }


def test_lila_species_aliases_compare_to_source_consensus():
    assert audit._canonical_species("monkeyvervet") == audit._canonical_species("vervetMonkey")


def test_lila_rejects_sequence_cross_site_or_split():
    data = _fixture_data()
    data["images"].append({"id": "S1/A1/a2.jpg", "seq_id": "seq1", "location": "B1"})
    with pytest.raises(ValueError, match="sequence crosses sites"):
        audit._audit_season(data, "S01.zip", {"A1"}, {"B1"}, {})


def test_lila_rejects_annotation_image_or_location_mismatch():
    data = _fixture_data()
    data["annotations"][0]["image_id"] = "absent.jpg"
    with pytest.raises(ValueError, match="references missing image"):
        audit._audit_season(data, "S01.zip", {"A1"}, {"B1"}, {})

    data = _fixture_data()
    data["annotations"][0]["location"] = "B1"
    with pytest.raises(ValueError, match="sequence or site mismatch"):
        audit._audit_season(data, "S01.zip", {"A1"}, {"B1"}, {})
