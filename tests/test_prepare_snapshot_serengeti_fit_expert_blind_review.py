from __future__ import annotations

from scripts.pretrained_reuse.prepare_snapshot_serengeti_fit_expert_blind_review import (
    _task_prompt,
    select_blind_cases,
)


def test_blind_cases_mix_fit_disagreements_with_matched_task_species_controls() -> None:
    fit_queries = [
        {
            "query_id": "fit:presence:zebra:e1",
            "event_id": "e1",
            "site_id": "s1",
            "task": "presence",
            "species": "zebra",
            "target": "yes",
            "image_paths": ["s1/a.jpg"],
        },
        {
            "query_id": "fit:presence:zebra:e2",
            "event_id": "e2",
            "site_id": "s2",
            "task": "presence",
            "species": "zebra",
            "target": "yes",
            "image_paths": ["s2/a.jpg"],
        },
        {
            "query_id": "fit:count:buffalo:e3",
            "event_id": "e3",
            "site_id": "s3",
            "task": "count",
            "species": "buffalo",
            "target": "2",
            "image_paths": ["s3/a.jpg"],
        },
        {
            "query_id": "fit:count:buffalo:e4",
            "event_id": "e4",
            "site_id": "s4",
            "task": "count",
            "species": "buffalo",
            "target": "2",
            "image_paths": ["s4/a.jpg"],
        },
    ]
    consensus = {
        "e1": {"zebra": "1"},
        "e2": {"zebra": "1"},
        "e3": {"buffalo": "2"},
        "e4": {"buffalo": "2"},
    }
    expert = {
        "e1": {},
        "e2": {"zebra": "1"},
        "e3": {"buffalo": "3"},
        "e4": {"buffalo": "2"},
    }
    audit_mismatches = [
        {
            "query_id": "fit:presence:zebra:e1",
            "task": "presence",
            "species": "zebra",
            "cohort_target": "yes",
            "expert_target": "no",
        },
        {
            "query_id": "fit:count:buffalo:e3",
            "task": "count",
            "species": "buffalo",
            "cohort_target": "2",
            "expert_target": "3",
        },
    ]

    cases = select_blind_cases(
        fit_queries,
        consensus,
        expert,
        set(),
        audit_mismatches,
        seed=17,
    )

    assert len(cases) == 4
    assert {case["case_type"] for case in cases} == {"targeted_review", "matched_control"}
    assert len({case["query"]["event_id"] for case in cases}) == 4
    for mismatch in audit_mismatches:
        task, species = mismatch["task"], mismatch["species"]
        controls = [
            case
            for case in cases
            if case["case_type"] == "matched_control"
            and case["query"]["task"] == task
            and case["query"]["species"] == species
        ]
        assert len(controls) == 1


def test_blind_case_selection_fails_when_a_matching_control_is_absent() -> None:
    query = {
        "query_id": "fit:presence:impala:e1",
        "event_id": "e1",
        "site_id": "s1",
        "task": "presence",
        "species": "impala",
        "target": "yes",
        "image_paths": ["s1/a.jpg"],
    }
    mismatch = {
        "query_id": query["query_id"],
        "task": "presence",
        "species": "impala",
        "cohort_target": "yes",
        "expert_target": "no",
    }

    try:
        select_blind_cases(
            [query],
            {"e1": {"impala": "1"}},
            {"e1": {}},
            set(),
            [mismatch],
        )
    except ValueError as exc:
        assert "no same-task/species control" in str(exc)
    else:
        raise AssertionError("selection must fail closed without a matched control")


def test_review_count_prompt_preserves_every_model_count_option() -> None:
    prompt = _task_prompt({"task": "count", "species": "wildebeest"})
    assert all(f"{value} /" in prompt for value in range(1, 11))
    assert "11-50" in prompt
    assert "51+" in prompt
