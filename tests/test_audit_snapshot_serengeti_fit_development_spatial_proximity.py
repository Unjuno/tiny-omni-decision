from __future__ import annotations

import pytest

from scripts.pretrained_reuse.audit_snapshot_serengeti_fit_development_spatial_proximity import (
    summarize_spatial_proximity,
)


def test_spatial_proximity_reports_nearest_fit_distances() -> None:
    result = summarize_spatial_proximity(
        fit_sites={"fit-a", "fit-b"},
        development_sites={"dev-a", "dev-b"},
        publisher_train_sites={"fit-a", "fit-b", "dev-a", "dev-b"},
        coordinates_by_site={
            "fit-a": {(0.0, 0.0)},
            "fit-b": {(1000.0, 0.0)},
            "dev-a": {(100.0, 0.0)},
            "dev-b": {(600.0, 0.0)},
        },
    )

    assert result["nearest_development_to_fit_meters"]["minimum"] == 100.0
    assert result["nearest_development_to_fit_meters"]["median"] == 250.0
    assert result["development_sites_with_nearest_fit_within_meters"]["500"] == 2
    assert result["all_fit_development_pairs_within_meters"]["500"] == 2


def test_spatial_proximity_rejects_site_overlap_or_nontrain_site() -> None:
    with pytest.raises(ValueError, match="disjoint"):
        summarize_spatial_proximity(
            {"same"},
            {"same"},
            {"same"},
            {"same": {(0.0, 0.0)}},
        )
    with pytest.raises(ValueError, match="outside publisher TRAIN"):
        summarize_spatial_proximity(
            {"fit"},
            {"publisher-val"},
            {"fit"},
            {"fit": {(0.0, 0.0)}, "publisher-val": {(1.0, 1.0)}},
        )
