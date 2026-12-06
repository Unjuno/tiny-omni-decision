from scripts.pretrained_reuse.audit_snapshot_serengeti_expert_train_support import (
    summarize_train_support,
)


def test_train_support_excludes_impossible_and_human_targets() -> None:
    consensus = {
        "a": {"site": "S1", "species": {"zebra", "buffalo"}},
        "b": {"site": "S2", "species": {"wildebeest"}},
        "c": {"site": "S2", "species": {"human", "zebra"}},
        "d": {"site": "S3", "species": {"buffalo"}},
    }
    gold = {
        "a": {"site": "S1", "species": {"zebra", "buffalo"}},
        "b": {"site": "S2", "species": {"zebra"}},
        "c": {"site": "S2", "species": {"human", "zebra"}},
        "d": {"site": "S3", "species": {"impossible"}},
    }

    result = summarize_train_support(consensus, gold)

    assert result["valid_expert_event_comparisons"] == 3
    assert result["exact_species_set_matches"] == 2
    assert result["human_events_excluded_from_modelable_overlap"] == 1
    assert result["modelable_expert_events"] == 2
    assert result["modelable_site_count"] == 2
    assert result["species_support"]["zebra"] == {
        "expert_positive_events": 2,
        "expert_positive_sites": 2,
        "tp": 1,
        "fp": 0,
        "fn": 1,
        "tn": 0,
        "positive_precision": 1.0,
        "positive_recall": 0.5,
    }


def test_no_validation_or_expert_overlap_returns_empty_support() -> None:
    result = summarize_train_support(
        {"train": {"site": "S1", "species": {"zebra"}}},
        {"other": {"site": "S2", "species": {"zebra"}}},
    )

    assert result["matched_train_events"] == 0
    assert result["exact_species_set_matches"] == 0
    assert result["species_support"] == {}


def test_multi_species_sets_are_compared_as_sets() -> None:
    result = summarize_train_support(
        {"e": {"site": "S1", "species": {"zebra", "buffalo"}}},
        {"e": {"site": "S1", "species": {"buffalo", "zebra"}}},
    )

    assert result["exact_species_set_matches"] == 1
    assert result["exact_species_set_match_rate"] == 1.0
