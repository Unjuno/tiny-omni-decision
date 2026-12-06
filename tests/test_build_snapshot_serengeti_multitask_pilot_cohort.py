import pytest

from scripts.pretrained_reuse.build_snapshot_serengeti_multitask_pilot_cohort import (
    select_balanced_event_ids,
)


@pytest.fixture
def events():
    return {
        "p1": {"species": {"zebra"}, "site_id": "s1"},
        "p2": {"species": {"zebra"}, "site_id": "s2"},
        "p3": {"species": {"zebra"}, "site_id": "s3"},
        "n1": {"species": {"buffalo"}, "site_id": "s1"},
        "n2": {"species": {"buffalo"}, "site_id": "s2"},
        "n3": {"species": set(), "site_id": "s3"},
    }


def test_balanced_event_selection_is_deterministic_unique_and_label_specific(events):
    selected = select_balanced_event_ids(
        events,
        species="zebra",
        positive=True,
        sample_size=2,
        seed=17,
        split="fit",
    )
    assert selected == select_balanced_event_ids(
        events,
        species="zebra",
        positive=True,
        sample_size=2,
        seed=17,
        split="fit",
    )
    assert len(set(selected)) == 2
    assert all("zebra" in events[event_id]["species"] for event_id in selected)
    assert len({events[event_id]["site_id"] for event_id in selected}) == 2


def test_count_queries_can_be_filtered_to_agreed_labels(events):
    selected = select_balanced_event_ids(
        events,
        species="zebra",
        positive=True,
        sample_size=1,
        seed=17,
        split="development",
        count_agreement={"p1": False, "p2": True, "p3": False},
    )
    assert selected == ["p2"]


def test_selection_fails_closed_when_support_is_insufficient(events):
    with pytest.raises(ValueError, match="insufficient negative support"):
        select_balanced_event_ids(
            events,
            species="zebra",
            positive=False,
            sample_size=4,
            seed=17,
            split="fit",
        )
