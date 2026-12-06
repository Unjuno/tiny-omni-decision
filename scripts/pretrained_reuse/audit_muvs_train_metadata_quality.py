"""Audit only the licensed MUVS train metadata and split-group proxies."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

EXPECTED_MD5 = "8fd1d426e0b4308655ea71884d1b0c8e"
EXPECTED_SHA256 = "df25517793df22f9f57eef1f8f0ffba131d98b5958313110a5d9a7592820912b"
SENSOR_CHANNELS = (
    "Accelerometer_x",
    "Accelerometer_y",
    "Accelerometer_z",
    "Gyroscope_x",
    "Gyroscope_y",
    "Gyroscope_z",
    "Magnetometer_x",
    "Magnetometer_y",
    "Magnetometer_z",
    "Orientation_x",
    "Orientation_y",
    "Orientation_z",
    "AmbientLight",
    "Pressure",
    "Proximity",
    "LOC_Latitude",
    "LOC_Longitude",
    "LOC_Speed",
)


def _archive_hashes(path: Path) -> tuple[str, str]:
    sha = hashlib.sha256()
    md5 = hashlib.md5()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
            md5.update(chunk)
    return md5.hexdigest(), sha.hexdigest()


def venue_date_group(event_id: str) -> tuple[str, str] | None:
    """Extract a conservative venue/date proxy from publisher event filenames."""
    date_match = re.search(r"(20\d{6})$", event_id)
    if date_match is None:
        return None
    lowered = event_id.casefold()
    venue = next(
        (
            name
            for prefix, name in (
                ("naperville", "naperville"),
                ("waukegan", "waukegan"),
                ("chicagofire", "chicago"),
                ("chicagosky", "chicago"),
                ("blackhawks", "chicago"),
                ("bull_", "chicago"),
                ("loyola", "chicago"),
            )
            if lowered.startswith(prefix)
        ),
        None,
    )
    return (venue, date_match.group(1)) if venue else None


def _is_present(value: Any) -> bool:
    return str(value or "").strip().casefold() not in {"", "nan", "none", "null"}


def audit_muvs_train_archive(path: Path) -> dict[str, Any]:
    """Validate the pinned archive while never opening test CSV payloads."""
    md5, sha256 = _archive_hashes(path)
    if md5 != EXPECTED_MD5 or sha256 != EXPECTED_SHA256:
        raise ValueError("MUVS Zenodo v1.0 data.zip hash mismatch")

    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        train_fragments = sorted(
            name
            for name in names
            if name.startswith("data/fragments/train/") and name.endswith("_FRAGMENTS.csv")
        )
        test_fragment_names = sorted(
            name
            for name in names
            if name.startswith("data/fragments/test/") and name.endswith("_FRAGMENTS.csv")
        )
        train_events = {
            Path(name).name.removesuffix("_FRAGMENTS.csv") for name in train_fragments
        }
        test_events = {
            Path(name).name.removesuffix("_FRAGMENTS.csv") for name in test_fragment_names
        }
        if not train_events or not test_events or train_events & test_events:
            raise ValueError("MUVS split event filenames are empty or overlap")

        candidate_cameras: dict[tuple[str, str, str], set[str]] = defaultdict(set)
        sensor_rows = 0
        sensor_nonempty: Counter[str] = Counter()
        event_sensor_rows: Counter[str] = Counter()
        for member in train_fragments:
            event_from_name = Path(member).name.removesuffix("_FRAGMENTS.csv")
            with archive.open(member) as binary:
                rows = csv.DictReader(io.TextIOWrapper(binary, encoding="utf-8-sig", newline=""))
                required = {"event_id", "camera_id", "period", "fragment_id", *SENSOR_CHANNELS}
                if rows.fieldnames is None or not required.issubset(rows.fieldnames):
                    raise ValueError(f"train fragment schema mismatch: {member}")
                for row in rows:
                    event = row["event_id"]
                    if event != event_from_name:
                        raise ValueError(f"train row/event filename mismatch: {member}")
                    fragment = re.match(r"^(\d+)_cam_", row["fragment_id"])
                    if fragment is None:
                        raise ValueError(f"unrecognized train fragment ID: {row['fragment_id']}")
                    key = (event, row["period"], fragment.group(1))
                    candidate_cameras[key].add(row["camera_id"])
                    sensor_rows += 1
                    event_sensor_rows[event] += 1
                    for channel in SENSOR_CHANNELS:
                        sensor_nonempty[channel] += _is_present(row[channel])

        annotations_by_event = {
            Path(name).name.removesuffix("_ANNOTATIONS.csv"): name
            for name in names
            if name.startswith("data/annotations/") and name.endswith("_ANNOTATIONS.csv")
        }
        if not train_events.issubset(annotations_by_event):
            raise ValueError("a train event is missing its annotation member")

        label_counts: Counter[str] = Counter()
        options_per_fragment: Counter[str] = Counter()
        event_fragment_counts: Counter[str] = Counter()
        annotation_rows = 0
        mismatches = 0
        for event in sorted(train_events):
            member = annotations_by_event[event]
            with archive.open(member) as binary:
                rows = csv.DictReader(io.TextIOWrapper(binary, encoding="utf-8-sig", newline=""))
                if rows.fieldnames is None or not {
                    "event",
                    "period",
                    "fragment_number",
                    "camera_selected",
                }.issubset(rows.fieldnames):
                    raise ValueError(f"train annotation schema mismatch: {member}")
                for row in rows:
                    annotation_rows += 1
                    annotation_event = row["event"].removesuffix("_filtered")
                    if annotation_event != event:
                        raise ValueError(f"train annotation/event filename mismatch: {member}")
                    key = (event, row["period"], row["fragment_number"])
                    candidates = candidate_cameras.get(key)
                    if not candidates:
                        raise ValueError(f"train annotation has no candidate fragment: {key}")
                    label = row["camera_selected"]
                    if label not in candidates:
                        mismatches += 1
                    options_per_fragment[str(len(candidates))] += 1
                    label_counts[label] += 1
                    event_fragment_counts[event] += 1

    train_groups = {venue_date_group(event) for event in train_events}
    test_groups = {venue_date_group(event) for event in test_events}
    train_groups.discard(None)
    test_groups.discard(None)
    group_overlap = sorted(train_groups & test_groups)
    total_labels = sum(label_counts.values())
    return {
        "status": "TRAIN_METADATA_GROUP_SCREEN_NOT_ADMITTED",
        "source": {
            "record": "Zenodo MUVS v1.0, record 20708683",
            "license": (
                "Zenodo v1.0 declares CC-BY-4.0 for the deposited record; "
                "separate GCS video rights remain unverified"
            ),
            "archive_md5": md5,
            "archive_sha256": sha256,
            "archive_bytes": path.stat().st_size,
        },
        "train_only": {
            "train_event_count": len(train_events),
            "train_sensor_rows": sensor_rows,
            "train_fragments_with_labels": annotation_rows,
            "candidate_set_mismatches": mismatches,
            "candidate_count_distribution": dict(sorted(options_per_fragment.items())),
            "selected_camera_label_counts": dict(sorted(label_counts.items())),
            "global_label_majority_fraction": max(label_counts.values()) / total_labels,
            "sensor_channel_nonempty_rows": dict(sorted(sensor_nonempty.items())),
            "sensor_channel_total_rows": sensor_rows,
            "sensor_rows_by_event": dict(sorted(event_sensor_rows.items())),
            "label_fragments_by_event": dict(sorted(event_fragment_counts.items())),
        },
        "split_group_screen": {
            "test_event_content_opened": False,
            "test_event_filename_count": len(test_events),
            "train_venue_date_proxy_groups": len(train_groups),
            "test_venue_date_proxy_groups": len(test_groups),
            "overlapping_venue_date_proxy_groups": [
                f"{venue}/{date}" for venue, date in group_overlap
            ],
            "grouping_is_filename_heuristic_not_verified_person_or_session_identity": True,
        },
        "external_video": {
            "video_payload_opened": False,
            "rights_verified_by_zenodo_archive_license": False,
            "publisher_estimate_bytes": 164900000000,
        },
        "model_or_features_loaded": False,
        "gpu_used": False,
        "sealed_evaluation_accessed": False,
        "fit_admitted": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_zip", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit_muvs_train_archive(args.data_zip)
    serialized = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    print(serialized, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
