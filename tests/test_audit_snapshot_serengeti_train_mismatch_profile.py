from scripts.pretrained_reuse.audit_snapshot_serengeti_train_mismatch_profile import (
    profile_train_species_mismatches,
)


def test_casefolded_labels_match_without_creating_false_mismatch():
    result = profile_train_species_mismatches(
        {"event-1": {"site": "B03", "species": {"otherBird"}}},
        {"event-1": {"otherbird"}},
        {"B03"},
    )

    assert result["exact_species_set_matches"] == 1
    assert result["species_set_mismatches"] == 0


def test_profiles_missing_and_extra_species_and_excludes_human_events():
    result = profile_train_species_mismatches(
        {
            "event-1": {"site": "B03", "species": {"zebra", "lion"}},
            "event-2": {"site": "B04", "species": {"human", "zebra"}},
        },
        {
            "event-1": {"zebra", "gazelle"},
            "event-2": {"human"},
        },
        {"B03", "B04"},
    )

    assert result["train_source_events"] == 2
    assert result["source_human_excluded_events"] == 1
    assert result["matched_nonhuman_events"] == 1
    assert result["species_set_mismatches"] == 1
    assert result["missing_species_frequency"] == {"lion": 1}
    assert result["extra_species_frequency"] == {"gazelle": 1}
    assert result["mismatches_by_train_site"] == {"B03": 1}


def test_missing_source_crosswalk_row_is_not_counted_as_species_mismatch():
    result = profile_train_species_mismatches(
        {"event-1": {"site": "B03", "species": {"zebra"}}},
        {},
        {"B03"},
    )

    assert result["missing_lila_subjects"] == 1
    assert result["species_set_mismatches"] == 0


def test_empty_only_lila_subject_is_a_species_mismatch_not_a_missing_subject():
    result = profile_train_species_mismatches(
        {"event-1": {"site": "B03", "species": {"zebra"}}},
        {"event-1": set()},
        {"B03"},
    )

    assert result["missing_lila_subjects"] == 0
    assert result["species_set_mismatches"] == 1
    assert result["missing_species_frequency"] == {"zebra": 1}
