from collections import Counter

from scripts.package_greatest_hits_blind_review import MODALITIES
from scripts.package_greatest_hits_counterbalanced_review import REVIEWERS, assignments


def _source_rows(count=21):
    return [
        {
            "parent": f"event-{index}",
            "event_row": index,
            "released_labels": ["wood", "hit", "static"],
        }
        for index in range(count)
    ]


def test_counterbalancing_assigns_each_event_modality_to_two_distinct_reviewers():
    token = iter(f"opaque-{index:03d}" for index in range(len(REVIEWERS) * 21))
    public, restricted = assignments(_source_rows(), id_factory=lambda _n: next(token))

    assert set(public) == set(REVIEWERS)
    assert all(len(rows) == 21 for rows in public.values())
    assert all(
        Counter(row["modality"] for row in rows) == Counter({m: 7 for m in MODALITIES})
        for rows in public.values()
    )
    cells = Counter((row["source_index"], row["modality"]) for row in restricted)
    assert set(cells) == {
        (event_index, modality) for event_index in range(21) for modality in MODALITIES
    }
    assert set(cells.values()) == {2}
    for reviewer in REVIEWERS:
        reviewer_rows = [row for row in restricted if row["reviewer"] == reviewer]
        assert len({row["source_index"] for row in reviewer_rows}) == 21


def test_reviewer_does_not_receive_multiple_conditions_for_one_source_event():
    public, restricted = assignments(_source_rows(), id_factory=lambda _n: str(_n))
    del public

    for reviewer in REVIEWERS:
        rows = [row for row in restricted if row["reviewer"] == reviewer]
        assert len({row["source_index"] for row in rows}) == len(rows)
