"""Build a fresh sub-SEVIR development split from source-group metadata only."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

SPLIT_SEED = 17
TRAIN_PERCENT = 80


class DisjointSet:
    def __init__(self, values: list[str]) -> None:
        self.parent = {value: value for value in values}
        self.size = {value: 1 for value in values}

    def find(self, value: str) -> str:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if self.size[left_root] < self.size[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        self.size[left_root] += self.size[right_root]


def _event_record(row: dict[str, str]) -> dict[str, Any]:
    center = datetime.fromisoformat(row["time_utc"])
    offsets = [int(value) for value in row["minute_offsets"].split(":") if value]
    if not offsets:
        raise ValueError(f"event {row['id']} has no frame offsets")
    return {
        "episode_id": row["episode_id"].strip(),
        "start": center + timedelta(minutes=min(offsets)),
        "end": center + timedelta(minutes=max(offsets)),
        "lat_min": float(row["llcrnrlat"]),
        "lat_max": float(row["urcrnrlat"]),
        "lon_min": float(row["llcrnrlon"]),
        "lon_max": float(row["urcrnrlon"]),
    }


def _boxes_intersect(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return max(left["lat_min"], right["lat_min"]) <= min(left["lat_max"], right["lat_max"]) and max(
        left["lon_min"], right["lon_min"]
    ) <= min(left["lon_max"], right["lon_max"])


def _group_fingerprint(event_ids: list[str]) -> str:
    payload = "\n".join(sorted(event_ids)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_split(manifest: dict[str, Any], catalog_rows: list[dict[str, str]]) -> dict[str, Any]:
    frozen_groups = manifest["split_group_ids"]
    if set(frozen_groups) != {"train", "validation"}:
        raise ValueError("source manifest must contain train and validation groups")
    old_train = set(frozen_groups["train"])
    old_validation = set(frozen_groups["validation"])
    if old_train & old_validation:
        raise ValueError("frozen source split has event ID overlap")
    selected_ids = old_train | old_validation

    records: dict[str, dict[str, Any]] = {}
    for row in catalog_rows:
        event_id = row.get("id", "")
        if event_id not in selected_ids or row.get("img_type") != "vis":
            continue
        if event_id in records:
            raise ValueError(f"multiple vis catalog rows for event {event_id}")
        records[event_id] = _event_record(row)
    missing = selected_ids - records.keys()
    if missing:
        raise ValueError(f"catalog lacks {len(missing)} selected event IDs")

    disjoint = DisjointSet(sorted(selected_ids))
    episode_members: dict[str, list[str]] = defaultdict(list)
    for event_id, record in records.items():
        if record["episode_id"]:
            episode_members[record["episode_id"]].append(event_id)
    for event_ids in episode_members.values():
        for event_id in event_ids[1:]:
            disjoint.union(event_ids[0], event_id)

    ordered = sorted(selected_ids, key=lambda event_id: records[event_id]["start"])
    active: list[str] = []
    space_time_links = 0
    for event_id in ordered:
        record = records[event_id]
        active = [active_id for active_id in active if records[active_id]["end"] >= record["start"]]
        for active_id in active:
            if _boxes_intersect(record, records[active_id]):
                disjoint.union(event_id, active_id)
                space_time_links += 1
        active.append(event_id)

    components: dict[str, list[str]] = defaultdict(list)
    for event_id in selected_ids:
        components[disjoint.find(event_id)].append(event_id)
    contaminated_roots = {
        root for root, event_ids in components.items() if set(event_ids) & old_validation
    }
    excluded_old_train = {
        event_id
        for root in contaminated_roots
        for event_id in components[root]
        if event_id in old_train
    }

    new_groups: list[tuple[str, list[str]]] = []
    for root, event_ids in components.items():
        if root in contaminated_roots:
            continue
        fingerprint = _group_fingerprint(event_ids)
        new_groups.append((fingerprint, sorted(event_ids)))
    new_groups.sort()

    assigned: dict[str, list[str]] = {"train": [], "validation": []}
    assigned_fingerprints: dict[str, list[str]] = {"train": [], "validation": []}
    group_id_by_event: dict[str, str] = {}
    for fingerprint, event_ids in new_groups:
        digest = hashlib.sha256(
            f"subsevir-source-group-v1:{SPLIT_SEED}:{fingerprint}".encode()
        ).digest()
        bucket = int.from_bytes(digest[:8], "big") % 100
        split = "train" if bucket < TRAIN_PERCENT else "validation"
        assigned_fingerprints[split].append(fingerprint)
        assigned[split].extend(event_ids)
        group_id_by_event.update({event_id: fingerprint for event_id in event_ids})

    sample_ids: dict[str, list[str]] = {"train": [], "validation": []}
    for row in manifest["windows"]:
        event_id = row.get("event_id")
        if event_id in assigned["train"]:
            sample_ids["train"].append(row["sample_id"])
        elif event_id in assigned["validation"]:
            sample_ids["validation"].append(row["sample_id"])

    if set(assigned["train"]) & set(assigned["validation"]):
        raise ValueError("new source-group split has event ID overlap")
    if set(assigned["train"]) | set(assigned["validation"]) != old_train - excluded_old_train:
        raise ValueError("new split does not account for the eligible original train IDs")

    return {
        "schema_version": 1,
        "split_seed": SPLIT_SEED,
        "train_percent_by_group_hash": TRAIN_PERCENT,
        "grouping_rule": (
            "Union same nonempty NOAA episode_id; also union when original catalog "
            "full-sequence time intervals overlap and vis 384-km lat/lon bounding "
            "boxes intersect. Components touching any prior validation event are "
            "excluded. Remaining prior-train components are hash-assigned 80/20."
        ),
        "prior_exposed_validation_used": False,
        "source_manifest_sha256": hashlib.sha256(
            json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "source_windows_sha256": manifest["windows_sha256"],
        "source_event_ids": {
            "original_train": len(old_train),
            "original_validation_excluded": len(old_validation),
            "original_train_excluded_due_to_group_touching_validation": len(excluded_old_train),
            "eligible_original_train": len(old_train - excluded_old_train),
        },
        "event_group_ids": group_id_by_event,
        "grouping": {
            "selected_event_ids": len(selected_ids),
            "components_before_exclusion": len(components),
            "components_touching_prior_validation": len(contaminated_roots),
            "space_time_links": space_time_links,
            "eligible_components": len(new_groups),
            "largest_eligible_component_events": max(len(event_ids) for _, event_ids in new_groups),
        },
        "splits": {
            split: {
                "group_ids": assigned_fingerprints[split],
                "event_ids": sorted(assigned[split]),
                "sample_ids": sorted(sample_ids[split]),
                "group_count": len(assigned_fingerprints[split]),
                "event_count": len(assigned[split]),
                "window_count": len(sample_ids[split]),
            }
            for split in ("train", "validation")
        },
        "labels_or_predictions_read": False,
    }


def run(manifest_path: Path, catalog_path: Path) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    selected_ids = set(manifest["split_group_ids"]["train"]) | set(
        manifest["split_group_ids"]["validation"]
    )
    with catalog_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {
            "id",
            "img_type",
            "time_utc",
            "minute_offsets",
            "episode_id",
            "llcrnrlat",
            "llcrnrlon",
            "urcrnrlat",
            "urcrnrlon",
        }
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("catalog lacks source-group metadata columns")
        selected_rows = [
            row
            for row in reader
            if row.get("id", "") in selected_ids and row.get("img_type") == "vis"
        ]
    result = build_split(manifest, selected_rows)
    result["source_manifest_sha256"] = _sha256_file(manifest_path)
    result["source_catalog_sha256"] = _sha256_file(catalog_path)
    result["source_catalog_bytes"] = catalog_path.stat().st_size
    return result


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(run(args.manifest, args.catalog), indent=2) + "\n")


if __name__ == "__main__":
    main()
