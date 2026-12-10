"""Derive validation source-group IDs from pinned metadata, without reading pixels."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from scripts.pretrained_reuse.audit_subsevir_publisher_split import read_ids
from scripts.pretrained_reuse.freeze_subsevir_train_split import (
    build_source_groups,
    load_event_metadata,
    sha256_file,
)

EXPECTED_VALIDATION_ID_SHA256 = "b95c288d5b9a9d85f8b4e020075cd5f2b84ac8939e6571eaba961c13cdb08e64"
EXPECTED_CATALOG_SHA256 = "3209386cde96ffa80ccec3c1919090ffc601333cc651116f9fc48f224a5c2f57"


def derive_groups(
    *,
    validation_metadata_zarr: Path,
    catalog_path: Path,
    ordered_feature_event_ids_path: Path,
    output_dir: Path,
    zarr_site_packages: Path | None = None,
) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite source-group receipt: {output_dir}")
    if zarr_site_packages is not None:
        if not zarr_site_packages.is_dir():
            raise FileNotFoundError(zarr_site_packages)
        sys.path.append(str(zarr_site_packages))
    if sha256_file(catalog_path) != EXPECTED_CATALOG_SHA256:
        raise ValueError("Pinned SEVIR catalog hash mismatch")

    event_ids, _ = read_ids(
        validation_metadata_zarr,
        expected_prefix="validation",
        metadata_only=True,
    )
    ordered_digest = hashlib.sha256("\n".join(event_ids).encode("utf-8")).hexdigest()
    if ordered_digest != EXPECTED_VALIDATION_ID_SHA256:
        raise ValueError("Validation event ID order does not match the audited publisher split")
    feature_event_ids = np.load(ordered_feature_event_ids_path, mmap_mode="r").astype(str)
    if feature_event_ids.tolist() != event_ids:
        raise ValueError("Extracted feature row IDs do not match publisher validation order")

    events = load_event_metadata(catalog_path, set(event_ids))
    components = build_source_groups(
        events,
        max_time_gap_hours=4.0,
        spatial_gap_degrees=0.0,
    )
    if {event_id for component in components for event_id in component} != set(event_ids):
        raise ValueError("Source groups do not exactly cover validation event IDs")
    event_to_group: dict[str, str] = {}
    memberships: list[dict[str, Any]] = []
    for component in components:
        digest = hashlib.sha256("\n".join(sorted(component)).encode("utf-8")).hexdigest()
        for event_id in component:
            event_to_group[event_id] = digest
        memberships.append({"group_id": digest, "event_ids": sorted(component)})
    row_group_ids = np.asarray([event_to_group[event_id] for event_id in event_ids], dtype="U64")

    output_dir.mkdir(parents=True)
    np.save(output_dir / "ordered_event_ids.npy", np.asarray(event_ids, dtype="U64"))
    np.save(output_dir / "source_group_ids.npy", row_group_ids)
    report: dict[str, Any] = {
        "status": "PASS_VALIDATION_SOURCE_GROUPS_DERIVED",
        "group_rule": (
            "same NOAA episode plus overlapping source event windows within 4 hours "
            "and zero bbox gap"
        ),
        "input_mode": "publisher validation metadata-only IDs/timestamps plus pinned catalog",
        "features_or_labels_read": False,
        "sealed_audit_used": False,
        "event_rows": len(event_ids),
        "unique_events": len(set(event_ids)),
        "unique_candidate_source_groups": len(components),
        "group_size_histogram": {
            str(key): value for key, value in sorted(Counter(map(len, components)).items())
        },
        "ordered_event_ids_sha256": ordered_digest,
        "ordered_source_group_ids_sha256": hashlib.sha256(
            "\n".join(row_group_ids.tolist()).encode("ascii")
        ).hexdigest(),
        "catalog_sha256": EXPECTED_CATALOG_SHA256,
        "ordered_feature_event_ids_sha256": hashlib.sha256(
            "\n".join(feature_event_ids.tolist()).encode("utf-8")
        ).hexdigest(),
        "interpretation": (
            "Candidate source-group bootstrap unit; metadata rule is not proof that all "
            "physical storm dependence has been captured."
        ),
    }
    (output_dir / "group-membership.json").write_text(
        json.dumps(memberships, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "group-report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-metadata-zarr", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--ordered-feature-event-ids", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--zarr-site-packages", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            derive_groups(
                validation_metadata_zarr=args.validation_metadata_zarr,
                catalog_path=args.catalog,
                ordered_feature_event_ids_path=args.ordered_feature_event_ids,
                output_dir=args.output_dir,
                zarr_site_packages=args.zarr_site_packages,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
