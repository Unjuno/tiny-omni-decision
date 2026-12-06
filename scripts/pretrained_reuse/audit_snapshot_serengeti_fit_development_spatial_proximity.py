"""Measure spatial proximity between fit and development camera sites."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

COHORT_SHA256 = "b82c49ba9027fefa6118f3c63c35793ada36bb84745067bc0d5f1ab2dd806e3f"
CONSENSUS_SHA256 = "1cffda9c0dbc71596b1d258f569d1c0fc7f46e2bde2e95e9e0378d379b4c5180"
SITE_SPLIT_SHA256 = "769281406407271a9f359c2d48013eb357c88d784f1533beb5ce85f7fcb20d7e"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _ids_hash(site_ids: set[str]) -> str:
    return hashlib.sha256("\n".join(sorted(site_ids)).encode()).hexdigest()


def summarize_spatial_proximity(
    fit_sites: set[str],
    development_sites: set[str],
    publisher_train_sites: set[str],
    coordinates_by_site: dict[str, set[tuple[float, float]]],
) -> dict[str, Any]:
    if not fit_sites or not development_sites or fit_sites & development_sites:
        raise ValueError("fit and development site IDs must be nonempty and disjoint")
    if not fit_sites | development_sites <= publisher_train_sites:
        raise ValueError("cohort contains a site outside publisher TRAIN")
    if set(coordinates_by_site) != fit_sites | development_sites:
        raise ValueError("coordinates are missing for selected cohort sites")
    if any(not points for points in coordinates_by_site.values()):
        raise ValueError("selected site has no coordinates")

    centroids = {
        site: (
            sum(point[0] for point in points) / len(points),
            sum(point[1] for point in points) / len(points),
        )
        for site, points in coordinates_by_site.items()
    }
    nearest = sorted(
        (
            site,
            min(math.dist(centroids[site], centroids[fit]) for fit in fit_sites),
        )
        for site in development_sites
    )
    distances = sorted(distance for _, distance in nearest)
    pairwise = [
        math.dist(centroids[fit], centroids[development])
        for fit in fit_sites
        for development in development_sites
    ]
    spreads = [
        math.dist(first, second)
        for points in coordinates_by_site.values()
        for first in points
        for second in points
    ]

    def percentile(values: list[float], fraction: float) -> float:
        position = (len(values) - 1) * fraction
        lower = math.floor(position)
        upper = math.ceil(position)
        weight = position - lower
        return values[lower] * (1 - weight) + values[upper] * weight

    return {
        "fit_site_count": len(fit_sites),
        "development_site_count": len(development_sites),
        "fit_development_site_overlap": 0,
        "publisher_train_only": True,
        "nearest_development_to_fit_meters": {
            "minimum": distances[0],
            "p25": percentile(distances, 0.25),
            "median": percentile(distances, 0.5),
            "p75": percentile(distances, 0.75),
            "maximum": distances[-1],
        },
        "development_sites_with_nearest_fit_within_meters": {
            str(radius): sum(distance < radius for distance in distances)
            for radius in (250, 500, 1000, 1500, 2000)
        },
        "all_fit_development_pairs_within_meters": {
            str(radius): sum(distance < radius for distance in pairwise)
            for radius in (250, 500, 1000, 1500, 2000)
        },
        "distinct_coordinate_variants_by_site": sum(
            len(points) > 1 for points in coordinates_by_site.values()
        ),
        "maximum_within_site_coordinate_spread_meters": max(spreads, default=0.0),
        "nearest_fit_site_by_development_site": [
            {"development_site": site, "distance_meters": distance}
            for site, distance in nearest
        ],
    }


def run_audit(
    cohort_path: Path,
    consensus_path: Path,
    publisher_split_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite audit: {output_path}")
    expected = {
        cohort_path: COHORT_SHA256,
        consensus_path: CONSENSUS_SHA256,
        publisher_split_path: SITE_SPLIT_SHA256,
    }
    hashes = {path.name: sha256_file(path) for path in expected}
    if any(hashes[path.name] != expected_hash for path, expected_hash in expected.items()):
        raise ValueError("pinned cohort, consensus, or publisher split hash mismatch")

    cohort = json.loads(cohort_path.read_text(encoding="utf-8"))
    fit_sites = {row["site_id"] for row in cohort["folds"]["fit"]["queries"]}
    development_sites = {
        row["site_id"] for row in cohort["folds"]["development"]["queries"]
    }
    if (
        _ids_hash(fit_sites) != cohort["site_split"]["fit_site_ids_sha256"]
        or _ids_hash(development_sites)
        != cohort["site_split"]["development_site_ids_sha256"]
    ):
        raise ValueError("cohort site identity hash mismatch")

    publisher_split = json.loads(publisher_split_path.read_text(encoding="utf-8"))
    publisher_train_sites = set(publisher_split["splits"]["train"])
    selected_sites = fit_sites | development_sites
    if not selected_sites <= publisher_train_sites:
        raise ValueError("cohort uses publisher validation or unknown site IDs")

    coordinates: dict[str, set[tuple[float, float]]] = {
        site: set() for site in selected_sites
    }
    with consensus_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"SiteID", "LocationX", "LocationY"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("consensus metadata lacks coordinate columns")
        for row in reader:
            site = row["SiteID"]
            if site not in selected_sites:
                continue
            coordinates[site].add((float(row["LocationX"]), float(row["LocationY"])))

    report = {
        "schema_version": 1,
        "audit_id": "snapshot-serengeti-fit-development-spatial-proximity-20261206",
        "status": "TRAIN_ONLY_SPATIAL_SPLIT_DIAGNOSTIC_NOT_INDEPENDENT_EVALUATION",
        "input_sha256": hashes,
        "fit_site_ids_sha256": _ids_hash(fit_sites),
        "development_site_ids_sha256": _ids_hash(development_sites),
        "coordinate_source": "Snapshot consensus LocationX/LocationY; UTM zone 36S, Arc1960",
        "uses": {
            "publisher_validation_sites": False,
            "publisher_validation_labels": False,
            "sealed_audit": False,
            "species_or_behavior_labels": False,
            "media": False,
            "model_predictions": False,
        },
        "limits": [
            (
                "Spatial proximity is measured between site centroids and does not "
                "reveal camera viewing-angle or habitat identity overlap."
            ),
            (
                "This is a diagnostic on the already-used fit/development split, "
                "not an independent quality evaluation."
            ),
            (
                "Distances use source-provided projected coordinates; coordinate "
                "precision and within-site spread are reported separately."
            ),
        ],
        "spatial_summary": summarize_spatial_proximity(
            fit_sites, development_sites, publisher_train_sites, coordinates
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--consensus", type=Path, required=True)
    parser.add_argument("--publisher-split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            run_audit(args.cohort, args.consensus, args.publisher_split, args.output),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
