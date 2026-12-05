from scripts.pretrained_reuse.analyze_snapshot_serengeti_train_support import (
    _summarize_train_events,
)


def test_train_support_excludes_human_and_requires_exact_identity_joins() -> None:
    events = {
        "human": {"site": "S1", "species": {"human"}, "counts": {"human": "1"}},
        "path-mismatch": {
            "site": "S1",
            "species": {"zebra"},
            "counts": {"zebra": "2"},
        },
        "species-mismatch": {
            "site": "S2",
            "species": {"zebra"},
            "counts": {"zebra": "2"},
        },
        "eligible-a": {
            "site": "S3",
            "species": {"zebra"},
            "counts": {"zebra": "2"},
        },
        "eligible-b": {
            "site": "S3",
            "species": {"zebra", "lion"},
            "counts": {"zebra": "2", "lion": "1"},
        },
    }
    source_paths = {
        "path-mismatch": {"a.JPG"},
        "species-mismatch": {"b.JPG"},
        "eligible-a": {"c.JPG"},
        "eligible-b": {"d.JPG", "e.JPG"},
    }
    lila_paths = {
        "path-mismatch": {"different.JPG"},
        "species-mismatch": {"b.JPG"},
        "eligible-a": {"C.jpg"},
        "eligible-b": {"d.jpg", "e.jpg"},
    }
    result = _summarize_train_events(
        events,
        source_paths,
        {
            "species-mismatch": {"lion"},
            "eligible-a": {"zebra"},
            "eligible-b": {"zebra", "lion"},
        },
        {
            "eligible-a": {"zebra": "2"},
            "eligible-b": {"zebra": "2", "lion": "3"},
        },
        lila_paths,
        {"eligible-a": {("c.JPG", 1)}, "eligible-b": {("d.JPG", 1), ("e.JPG", 2)}},
        {"eligible-a": {"seq-a"}, "eligible-b": {"seq-b"}},
    )

    assert result["counts"] == {
        "count_file_agreement_rows": 2,
        "count_file_disagreement_rows": 1,
        "eligible_exact_path_and_species_events": 2,
        "excluded_human_events": 1,
        "excluded_nonexact_path_set": 1,
        "excluded_nonexact_species_set": 1,
        "species_event_rows": 3,
        "train_consensus_events": 5,
        "wildlife_events": 4,
    }
    assert result["eligible_train_sites"] == 1
    assert result["eligible_train_events"] == 2
    assert result["species_support"]["zebra"]["species_events"] == 2
    assert result["species_count_bin_support"]["lion|1"]["lila_count_agreement_rate"] == 0
