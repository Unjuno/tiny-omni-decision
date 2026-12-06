import pytest

from scripts.pretrained_reuse.audit_snapshot_serengeti_internal_site_split import (
    split_sites,
)


def test_site_split_is_deterministic_disjoint_and_complete():
    sites = {f"site-{i:03}" for i in range(20)}
    first = split_sites(sites, seed=17, development_site_count=4)
    assert first == split_sites(sites, seed=17, development_site_count=4)
    fit, development = first
    assert len(fit) == 16
    assert len(development) == 4
    assert fit.isdisjoint(development)
    assert fit | development == sites


@pytest.mark.parametrize(
    ("sites", "count"),
    [
        (set(), 1),
        ({"only"}, 1),
        ({"a", "b"}, 0),
        ({"a", "b"}, 2),
    ],
)
def test_site_split_rejects_invalid_development_size(sites, count):
    with pytest.raises(ValueError):
        split_sites(sites, seed=17, development_site_count=count)
