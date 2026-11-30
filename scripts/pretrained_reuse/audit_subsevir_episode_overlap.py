"""Audit NOAA episode overlap in a frozen sub-SEVIR split using catalog metadata only."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

EXPECTED_IMAGE_TYPES = {"vis", "ir069", "ir107", "vil", "lght"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_catalog_rows(
    split_group_ids: dict[str, list[str]], rows: list[dict[str, str]]
) -> dict[str, Any]:
    if set(split_group_ids) != {"train", "validation"}:
        raise ValueError("split_group_ids must contain exactly train and validation")

    if any(len(values) != len(set(values)) for values in split_group_ids.values()):
        raise ValueError("split group IDs must not contain duplicates")
    split_ids = {name: set(values) for name, values in split_group_ids.items()}
    if any(not values for values in split_ids.values()):
        raise ValueError("train and validation event groups must be nonempty")
    if any(not event_id for values in split_ids.values() for event_id in values):
        raise ValueError("event IDs must be nonempty strings")
    overlap = split_ids["train"] & split_ids["validation"]
    if overlap:
        raise ValueError(f"event IDs cross splits: {sorted(overlap)[:5]}")

    owner = {event_id: split for split, event_ids in split_ids.items() for event_id in event_ids}
    matched: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        event_id = row.get("id", "")
        if event_id in owner:
            matched[event_id].append(row)

    missing = sorted(set(owner) - matched.keys())
    if missing:
        raise ValueError(f"catalog is missing {len(missing)} frozen event IDs")

    episodes: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: {"train": set(), "validation": set()}
    )
    null_episode_counts = {"train": 0, "validation": 0}
    for event_id, event_rows in matched.items():
        image_types = {row.get("img_type", "").strip() for row in event_rows}
        if image_types != EXPECTED_IMAGE_TYPES or len(event_rows) != len(EXPECTED_IMAGE_TYPES):
            raise ValueError(f"event {event_id} does not map to exactly five sensor rows")
        episode_ids = {row.get("episode_id", "").strip() for row in event_rows}
        event_ids = {row.get("event_id", "").strip() for row in event_rows}
        if len(episode_ids) != 1 or len(event_ids) != 1:
            raise ValueError(f"catalog identity fields disagree across sensors for {event_id}")
        episode_id = next(iter(episode_ids))
        split = owner[event_id]
        if episode_id:
            episodes[episode_id][split].add(event_id)
        else:
            null_episode_counts[split] += 1

    cross_split = {
        episode_id: split_events
        for episode_id, split_events in episodes.items()
        if split_events["train"] and split_events["validation"]
    }
    return {
        "split_event_ids": {split: len(values) for split, values in split_ids.items()},
        "matched_event_ids": len(matched),
        "catalog_sensor_rows": sum(map(len, matched.values())),
        "sensor_types": sorted(EXPECTED_IMAGE_TYPES),
        "event_ids_with_noaa_episode_id": sum(
            len(split_events["train"]) + len(split_events["validation"])
            for split_events in episodes.values()
        ),
        "unique_noaa_episode_ids": len(episodes),
        "cross_split_noaa_episode_ids": sorted(cross_split),
        "cross_split_noaa_episode_count": len(cross_split),
        "cross_split_noaa_event_ids": {
            "train": sorted(
                event_id
                for split_events in cross_split.values()
                for event_id in split_events["train"]
            ),
            "validation": sorted(
                event_id
                for split_events in cross_split.values()
                for event_id in split_events["validation"]
            ),
        },
        "train_event_ids_in_cross_split_episodes": sum(
            len(split_events["train"]) for split_events in cross_split.values()
        ),
        "validation_event_ids_in_cross_split_episodes": sum(
            len(split_events["validation"]) for split_events in cross_split.values()
        ),
        "event_ids_without_noaa_episode_id": null_episode_counts,
        "unmatched_catalog_event_ids": 0,
        "prediction_or_label_fields_read": False,
    }


def run_audit(manifest_path: Path, catalog_path: Path) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    catalog_sha256 = sha256_file(catalog_path)
    selected_ids = {
        event_id
        for split in ("train", "validation")
        for event_id in manifest["split_group_ids"][split]
    }
    with catalog_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"id", "img_type", "episode_id", "event_id"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("catalog is missing required event identity columns")
        selected_rows = [row for row in reader if row.get("id", "") in selected_ids]

    audit = audit_catalog_rows(manifest["split_group_ids"], selected_rows)
    affected_events = {
        split: set(event_ids) for split, event_ids in audit["cross_split_noaa_event_ids"].items()
    }
    affected_windows = Counter(
        row["split"]
        for row in manifest["windows"]
        if row["event_id"] in affected_events[row["split"]]
    )
    audit["windows_in_cross_split_noaa_episodes"] = {
        "train": affected_windows["train"],
        "validation": affected_windows["validation"],
    }
    del audit["cross_split_noaa_event_ids"]

    return {
        "schema_version": 1,
        "source_catalog_sha256": catalog_sha256,
        "split_manifest_sha256": sha256_file(manifest_path),
        "split_windows_sha256": manifest["windows_sha256"],
        "split_grouping": "frozen event ID groups from sub-SEVIR Path A manifest",
        "audit": audit,
        "limitations": [
            "SEVIR episode_id is populated only for NOAA Storm Events.",
            "Event IDs without episode_id remain unknown, not proven disjoint.",
            "This audit reads source identity metadata only; it does not read model "
            "outputs or labels.",
            "No metric-impact estimate is produced.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    result = run_audit(args.manifest, args.catalog)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
