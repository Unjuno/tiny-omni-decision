from __future__ import annotations

from scripts.pretrained_reuse.prepare_snapshot_serengeti_site_stratified_count_review import (
    select_review_queries,
)


def _event(site: str, species: str, count_bin: str) -> dict[str, object]:
    event_id = f"{site}-{species}-{count_bin}"
    return {
        "site": site,
        "species": {species},
        "counts": {species: count_bin},
        "image_paths": [f"{site}/{event_id}.jpg"],
    }


def test_review_selection_is_deterministic_and_site_stratified() -> None:
    eligible = {
        **{f"e{i}": _event(f"site{i}", "zebra", "5") for i in range(5)},
        "control": _event("control-site", "zebra", "1"),
    }

    selected, support = select_review_queries(
        eligible,
        seed=17,
        primary_per_stratum=4,
        control_per_stratum=1,
        max_cases_per_site=1,
    )
    repeated, _ = select_review_queries(
        dict(reversed(list(eligible.items()))),
        seed=17,
        primary_per_stratum=4,
        control_per_stratum=1,
        max_cases_per_site=1,
    )

    assert selected == repeated
    assert len(selected) == 5
    assert len({item["event_id"] for item in selected}) == 5
    assert len({item["site_id"] for item in selected}) == 5
    assert support["zebra|5"]["selected_events"] == 4
    assert support["zebra|5"]["selected_sites"] == 4
    assert support["zebra|1"]["selected_events"] == 1


def test_sparse_stratum_is_reported_without_repeating_sites_or_events() -> None:
    eligible = {
        f"e{i}": _event(f"site{i}", "giraffe", "10") for i in range(3)
    }

    selected, support = select_review_queries(
        eligible,
        seed=17,
        primary_per_stratum=4,
        control_per_stratum=1,
        max_cases_per_site=3,
    )

    assert len(selected) == 3
    cell = support["giraffe|10"]
    assert cell == {
        "eligible_site_count": 3,
        "eligible_event_count": 3,
        "requested": 4,
        "selected_events": 3,
        "selected_sites": 3,
    }
