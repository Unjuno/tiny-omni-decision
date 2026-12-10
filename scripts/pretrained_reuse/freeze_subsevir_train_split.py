"""Freeze group-disjoint development splits for the sub-SEVIR training archive.

Only event IDs, timestamps, and the pinned SEVIR catalog are read. Feature and
label arrays, including sealed-audit examples, are never loaded by this tool.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

REQUIRED_CHANNELS = {"vis", "ir069", "ir107", "vil", "lght"}
EXPECTED_ARCHIVE_BYTES = 1_974_264_123
EXPECTED_ARCHIVE_MD5 = "94ae916d24224500c2f531bb61440dab"
EXPECTED_ARCHIVE_SHA256 = "3c8f89da9f28485dfa0b47f6f3394abe92cbf9be02f5c7bb6ca2deb2d6d05856"


@dataclass(frozen=True)
class EventMetadata:
    event_id: str
    episode_id: str
    start_time: datetime
    end_time: datetime
    center_time: datetime
    latitude_min: float
    latitude_max: float
    longitude_min: float
    longitude_max: float


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.size = [1] * size

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if self.size[left_root] < self.size[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        self.size[left_root] += self.size[right_root]


def load_event_metadata(catalog_path: Path, selected_ids: set[str]) -> list[EventMetadata]:
    """Join selected sample IDs to one VIL row in the pinned source catalog."""
    by_id: dict[str, list[dict[str, str]]] = defaultdict(list)
    with catalog_path.open("r", newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["id"] in selected_ids:
                by_id[row["id"]].append(row)

    missing = selected_ids - set(by_id)
    if missing:
        raise ValueError(f"{len(missing)} sample event IDs are absent from the catalog")

    events: list[EventMetadata] = []
    for event_id in sorted(selected_ids):
        rows = by_id[event_id]
        channels = [row["img_type"] for row in rows]
        if Counter(channels) != Counter(REQUIRED_CHANNELS):
            raise ValueError(
                f"{event_id} does not have exactly one of each required source channel"
            )
        vil_rows = [row for row in rows if row["img_type"] == "vil"]
        if len(vil_rows) != 1:
            raise ValueError(f"{event_id} does not have exactly one VIL catalog row")
        row = vil_rows[0]
        center = datetime.strptime(row["time_utc"], "%Y-%m-%d %H:%M:%S")
        offsets = [int(value) for value in row["minute_offsets"].split(":")]
        events.append(
            EventMetadata(
                event_id=event_id,
                episode_id=row["episode_id"],
                start_time=center + timedelta(minutes=min(offsets)),
                end_time=center + timedelta(minutes=max(offsets)),
                center_time=center,
                latitude_min=float(row["llcrnrlat"]),
                latitude_max=float(row["urcrnrlat"]),
                longitude_min=float(row["llcrnrlon"]),
                longitude_max=float(row["urcrnrlon"]),
            )
        )
    return events


def _intervals_overlap_with_gap(
    left_min: float, left_max: float, right_min: float, right_max: float, gap: float
) -> bool:
    return left_min <= right_max + gap and right_min <= left_max + gap


def build_source_groups(
    events: list[EventMetadata],
    *,
    max_time_gap_hours: float = 4.0,
    spatial_gap_degrees: float = 0.0,
) -> list[list[str]]:
    """Join shared NOAA episodes and spatially overlapping near-time windows."""
    ordered = sorted(events, key=lambda event: (event.center_time, event.event_id))
    union_find = UnionFind(len(ordered))
    by_episode: dict[str, list[int]] = defaultdict(list)
    for index, event in enumerate(ordered):
        if event.episode_id:
            by_episode[event.episode_id].append(index)
    for indices in by_episode.values():
        for index in indices[1:]:
            union_find.union(indices[0], index)

    active: list[int] = []
    max_center_delta = timedelta(hours=max_time_gap_hours + 4.0)
    for right_index, right in enumerate(ordered):
        cutoff = right.center_time - max_center_delta
        active = [index for index in active if ordered[index].center_time >= cutoff]
        for left_index in active:
            left = ordered[left_index]
            left_gap = max(timedelta(0), right.start_time - left.end_time)
            right_gap = max(timedelta(0), left.start_time - right.end_time)
            temporal_gap = max(left_gap, right_gap)
            if temporal_gap > timedelta(hours=max_time_gap_hours):
                continue
            if not _intervals_overlap_with_gap(
                left.latitude_min,
                left.latitude_max,
                right.latitude_min,
                right.latitude_max,
                spatial_gap_degrees,
            ):
                continue
            if not _intervals_overlap_with_gap(
                left.longitude_min,
                left.longitude_max,
                right.longitude_min,
                right.longitude_max,
                spatial_gap_degrees,
            ):
                continue
            union_find.union(left_index, right_index)
        active.append(right_index)

    components: dict[int, list[str]] = defaultdict(list)
    for index, event in enumerate(ordered):
        components[union_find.find(index)].append(event.event_id)
    return sorted(
        (sorted(members) for members in components.values()),
        key=lambda members: members[0],
    )


def assign_group_splits(
    components: list[list[str]], *, seed: int = 17
) -> dict[str, str]:
    """Assign whole source groups deterministically to 70/15/15 splits."""
    assignments: dict[str, str] = {}
    for members in components:
        component_key = hashlib.sha256("\n".join(members).encode("utf-8")).hexdigest()
        bucket = int(hashlib.sha256(f"{seed}\0{component_key}".encode("ascii")).hexdigest(), 16)
        fraction = bucket / (1 << 256)
        split = "train" if fraction < 0.70 else "validation" if fraction < 0.85 else "sealed_audit"
        for event_id in members:
            if event_id in assignments:
                raise ValueError(f"event ID was assigned more than once: {event_id}")
            assignments[event_id] = split
    return assignments


def sha256_ids(values: list[str]) -> str:
    payload = "\n".join(values).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_source_archive(path: Path) -> dict[str, Any]:
    if path.stat().st_size != EXPECTED_ARCHIVE_BYTES:
        raise ValueError(f"Unexpected source archive size: {path.stat().st_size}")
    md5 = hashlib.md5(usedforsecurity=False)
    sha256 = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            md5.update(chunk)
            sha256.update(chunk)
    md5_value = md5.hexdigest()
    sha256_value = sha256.hexdigest()
    if md5_value != EXPECTED_ARCHIVE_MD5:
        raise ValueError(f"Publisher MD5 mismatch: {md5_value}")
    if sha256_value != EXPECTED_ARCHIVE_SHA256:
        raise ValueError(f"Pinned archive SHA-256 mismatch: {sha256_value}")
    return {
        "bytes": EXPECTED_ARCHIVE_BYTES,
        "publisher_md5": md5_value,
        "sha256": sha256_value,
    }


def load_zarr_index(zarr_path: Path) -> tuple[list[str], list[int]]:
    """Read only ID/time coordinates; never touch feature or label arrays."""
    try:
        import numpy as np
        import zarr
    except ImportError as error:  # pragma: no cover - exercised in the local data runtime
        raise RuntimeError(
            "Install zarr 2.x and numcodecs in the data-audit environment"
        ) from error

    group = zarr.open_group(str(zarr_path), mode="r")
    ids = np.asarray(group["id"][:]).astype(str).tolist()
    time_values = np.asarray(group["n_samples"][:], dtype=np.int64).tolist()
    if len(ids) != len(time_values):
        raise ValueError("ID and time-coordinate lengths differ")
    return ids, time_values


def freeze_split(
    *,
    source_archive: Path,
    zarr_path: Path,
    catalog_path: Path,
    output_dir: Path,
    seed: int = 17,
    max_time_gap_hours: float = 4.0,
    spatial_gap_degrees: float = 0.0,
) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing split output: {output_dir}")
    archive_evidence = verify_source_archive(source_archive)
    ids, time_values = load_zarr_index(zarr_path)
    row_counts = Counter(ids)
    if set(row_counts.values()) != {12}:
        raise ValueError("Every event ID must have exactly 12 samples before split freezing")
    events = load_event_metadata(catalog_path, set(ids))
    components = build_source_groups(
        events,
        max_time_gap_hours=max_time_gap_hours,
        spatial_gap_degrees=spatial_gap_degrees,
    )
    assignments = assign_group_splits(components, seed=seed)
    if set(assignments) != set(ids):
        raise ValueError("Event IDs in the split and Zarr index differ")

    split_ids = {
        split: sorted(event_id for event_id, assigned in assignments.items() if assigned == split)
        for split in ("train", "validation", "sealed_audit")
    }
    split_rows = {
        split: [event_id for event_id in ids if assignments[event_id] == split]
        for split in split_ids
    }
    split_components = {
        split: [members for members in components if assignments[members[0]] == split]
        for split in split_ids
    }
    component_sizes = Counter(len(members) for members in components)
    timestamps_by_id: dict[str, list[int]] = defaultdict(list)
    for event_id, minute in zip(ids, time_values, strict=True):
        timestamps_by_id[event_id].append(minute)
    timestamp_anomalies = {
        "events_with_duplicate_n_samples_coordinate": sum(
            len(set(values)) != len(values) for values in timestamps_by_id.values()
        ),
        "events_with_non_five_minute_step_in_source_order": sum(
            any(right - left != 5 for left, right in zip(values, values[1:], strict=False))
            for values in timestamps_by_id.values()
        ),
    }

    output_dir.mkdir(parents=True)
    development_membership = {
        "seed": seed,
        "grouping": {
            "source_identity": "SEVIR event ID",
            "same_noaa_episode_is_one_group": True,
            "spatiotemporal_link": {
                "max_gap_hours_between_four_hour_event_windows": max_time_gap_hours,
                "latitude_longitude_interval_gap_degrees": spatial_gap_degrees,
            },
        },
        "train_event_ids": split_ids["train"],
        "validation_event_ids": split_ids["validation"],
    }
    sealed_membership = {
        "seed": seed,
        "sealed_audit_event_ids": split_ids["sealed_audit"],
    }
    (output_dir / "development-membership.json").write_text(
        json.dumps(development_membership, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "sealed-audit-membership.json").write_text(
        json.dumps(sealed_membership, indent=2) + "\n", encoding="utf-8"
    )

    report = {
        "status": "FROZEN_METADATA_ONLY_GROUP_SPLIT",
        "seed": seed,
        "source_archive": archive_evidence,
        "source_catalog_sha256": sha256_file(catalog_path),
        "zarr_metadata_sha256": hashlib.sha256((zarr_path / ".zmetadata").read_bytes()).hexdigest(),
        "source_group_count": len(components),
        "source_group_size_min_median_max": [
            min(component_sizes),
            sorted(size for size in component_sizes.elements())[len(components) // 2],
            max(component_sizes),
        ],
        "splits": {
            split: {
                "samples": len(split_rows[split]),
                "unique_event_ids": len(split_ids[split]),
                "source_groups": len(split_components[split]),
                "ordered_sample_id_sha256": sha256_ids(split_rows[split]),
                "sorted_event_id_sha256": sha256_ids(split_ids[split]),
            }
            for split in split_ids
        },
        "timestamp_anomalies": timestamp_anomalies,
        "feature_arrays_loaded": False,
        "label_arrays_loaded": False,
        "sealed_audit_features_or_labels_loaded": False,
        "interpretation": (
            "Event and near-time/spatial groups are kept intact. Physical storm "
            "independence is still unverified."
        ),
    }
    (output_dir / "split-report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-archive", type=Path, required=True)
    parser.add_argument("--zarr", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--max-time-gap-hours", type=float, default=4.0)
    parser.add_argument("--spatial-gap-degrees", type=float, default=0.0)
    args = parser.parse_args()
    print(
        json.dumps(
            freeze_split(
                source_archive=args.source_archive,
                zarr_path=args.zarr,
                catalog_path=args.catalog,
                output_dir=args.output_dir,
                seed=args.seed,
                max_time_gap_hours=args.max_time_gap_hours,
                spatial_gap_degrees=args.spatial_gap_degrees,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
