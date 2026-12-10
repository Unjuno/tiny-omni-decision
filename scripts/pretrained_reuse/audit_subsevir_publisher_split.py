"""Compare sub-SEVIR publisher train/validation source groups using metadata only."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from scripts.pretrained_reuse.freeze_subsevir_train_split import (
    build_source_groups,
    load_event_metadata,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_ids(
    zarr_path: Path, *, expected_prefix: str, metadata_only: bool = False
) -> tuple[list[str], list[int]]:
    try:
        import numpy as np
        import zarr
    except ImportError as error:  # pragma: no cover - local data runtime only
        raise RuntimeError("Install zarr 2.x and numpy in the data-audit environment") from error

    group = zarr.open_group(str(zarr_path), mode="r")
    if metadata_only and ("features" in group or "label_2d_class" in group):
        raise ValueError(f"Expected metadata-only {expected_prefix} Zarr view")
    ids = np.asarray(group["id"][:]).astype(str).tolist()
    timestamps = np.asarray(group["n_samples"][:], dtype=np.int64).tolist()
    counts = Counter(ids)
    if not ids or set(counts.values()) - set(range(1, 13)):
        raise ValueError(f"Unexpected {expected_prefix} event row count")
    return ids, timestamps


def summarize_group_overlap(
    train_event_ids: set[str],
    validation_event_ids: set[str],
    components: list[list[str]],
) -> dict[str, Any]:
    if train_event_ids & validation_event_ids:
        raise ValueError("Publisher train and validation event IDs overlap")
    if {event for group in components for event in group} != (
        train_event_ids | validation_event_ids
    ):
        raise ValueError("Source groups do not exactly cover publisher split IDs")
    cross_groups = [
        component
        for component in components
        if any(event in train_event_ids for event in component)
        and any(event in validation_event_ids for event in component)
    ]
    train_conflict_ids = sorted(
        event for component in cross_groups for event in component if event in train_event_ids
    )
    validation_conflict_ids = sorted(
        event
        for component in cross_groups
        for event in component
        if event in validation_event_ids
    )
    return {
        "source_group_count": len(components),
        "cross_partition_source_group_count": len(cross_groups),
        "train_event_ids_in_cross_groups": len(train_conflict_ids),
        "validation_event_ids_in_cross_groups": len(validation_conflict_ids),
        "train_event_ids_eligible_after_dropping_cross_groups": (
            len(train_event_ids) - len(train_conflict_ids)
        ),
        "validation_event_ids_eligible_after_dropping_cross_groups": (
            len(validation_event_ids) - len(validation_conflict_ids)
        ),
        "cross_groups_largest_sizes": sorted(
            (len(component) for component in cross_groups), reverse=True
        )[:20],
        "cross_group_event_ids": [sorted(component) for component in cross_groups],
    }


def audit_publisher_split(
    *, train_zarr_path: Path, validation_metadata_zarr_path: Path,
    catalog_path: Path, output_path: Path,
) -> dict[str, Any]:
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing audit: {output_path}")
    train_ids_rows, train_timestamps = read_ids(train_zarr_path, expected_prefix="train")
    validation_ids_rows, validation_timestamps = read_ids(
        validation_metadata_zarr_path, expected_prefix="validation", metadata_only=True
    )
    train_counts = Counter(train_ids_rows)
    validation_counts = Counter(validation_ids_rows)
    train_ids = set(train_counts)
    validation_ids = set(validation_counts)
    metadata = load_event_metadata(catalog_path, train_ids | validation_ids)
    components = build_source_groups(metadata, max_time_gap_hours=4.0, spatial_gap_degrees=0.0)
    overlap = summarize_group_overlap(train_ids, validation_ids, components)
    validation_sample_counts = Counter(validation_counts.values())
    report = {
        "status": "PUBLISHER_TRAIN_VALIDATION_METADATA_GROUP_AUDIT",
        "feature_or_label_arrays_loaded": False,
        "validation_feature_chunks_extracted": False,
        "sealed_audit_used": False,
        "group_rule": (
            "same NOAA episode plus overlapping source event windows within 4 hours "
            "and zero bbox gap"
        ),
        "train": {
            "event_ids": len(train_ids),
            "frame_rows": len(train_ids_rows),
            "events_not_exactly_12_rows": sum(value != 12 for value in train_counts.values()),
            "id_coordinate_sha256": hashlib.sha256(
                "\n".join(train_ids_rows).encode("utf-8")
            ).hexdigest(),
        },
        "validation": {
            "event_ids": len(validation_ids),
            "frame_rows": len(validation_ids_rows),
            "event_row_count_histogram": {
                str(key): value for key, value in sorted(validation_sample_counts.items())
            },
            "id_coordinate_sha256": hashlib.sha256(
                "\n".join(validation_ids_rows).encode("utf-8")
            ).hexdigest(),
        },
        "timestamp_anomalies": {
            "train_events_with_duplicate_timestamp": sum(
                len(set(train_timestamps[i : i + 12])) != 12
                for i in range(0, len(train_timestamps), 12)
            ),
            "validation_events_with_duplicate_timestamp": sum(
                len(set(values)) != len(values)
                for event_id in validation_ids
                for values in [
                    [
                        timestamp
                        for current_id, timestamp in zip(
                            validation_ids_rows, validation_timestamps, strict=True
                        )
                        if current_id == event_id
                    ]
                ]
            ),
        },
        "catalog_sha256": sha256_file(catalog_path),
        "publisher_partition_source_group_overlap": overlap,
        "interpretation": (
            "This checks source-group leakage using metadata only; zero overlap does not prove "
            "physical storm independence or label validity."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-zarr", type=Path, required=True)
    parser.add_argument("--validation-metadata-zarr", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            audit_publisher_split(
                train_zarr_path=args.train_zarr,
                validation_metadata_zarr_path=args.validation_metadata_zarr,
                catalog_path=args.catalog,
                output_path=args.output,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
