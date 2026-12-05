"""Audit only MUVS training metadata; never open test annotation members."""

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
TRAIN_PREFIX = "data/fragments/train/"
TEST_PREFIX = "data/fragments/test/"
ANNOTATION_PREFIX = "data/annotations/"
SENSOR_COLUMNS = (
    "Proximity",
    "Pressure",
    "AmbientLight",
    "UWBProvMac",
    "UWBRespList",
    "LOC_Accuracy",
    "LOC_Latitude",
    "LOC_Longitude",
    "LOC_Speed",
    "GPS_time",
    "Accelerometer_x",
    "Accelerometer_y",
    "Accelerometer_z",
    "Gyroscope_x",
    "Gyroscope_y",
    "Gyroscope_z",
    "Magnetometer_x",
    "Magnetometer_y",
    "Magnetometer_z",
    "Orientation_z",
    "Orientation_x",
    "Orientation_y",
)


def file_hashes(path: Path) -> dict[str, str]:
    md5 = hashlib.md5(usedforsecurity=False)
    sha256 = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            md5.update(block)
            sha256.update(block)
    return {"md5": md5.hexdigest(), "sha256": sha256.hexdigest()}


def _event_from_fragment_path(member: str) -> str:
    name = Path(member).name
    suffix = "_FRAGMENTS.csv"
    if not name.endswith(suffix):
        raise ValueError(f"unexpected fragment filename: {member}")
    return name[: -len(suffix)]


def _read_train_fragment(zf: zipfile.ZipFile, member: str) -> tuple[list[dict[str, str]], set[str]]:
    event = _event_from_fragment_path(member)
    rows: list[dict[str, str]] = []
    candidates: dict[tuple[str, str], set[str]] = defaultdict(set)
    with (
        zf.open(member) as binary,
        io.TextIOWrapper(binary, encoding="utf-8-sig", newline="") as text,
    ):
        reader = csv.DictReader(text)
        required = {
            "event_id",
            "sport_genre",
            "camera_id",
            "period",
            "fragment_id",
            "ActiveCameras",
            *SENSOR_COLUMNS,
        }
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"missing columns in train fragment file {member}")
        for row in reader:
            if row["event_id"] != event:
                raise ValueError(f"event identity mismatch in {member}")
            match = re.match(r"^(\d+)_cam_", row["fragment_id"])
            if not match:
                raise ValueError(f"unparseable fragment ID in {member}: {row['fragment_id']}")
            fragment_number = match.group(1)
            key = (row["period"], fragment_number)
            candidates[key].add(row["camera_id"])
            rows.append(row)
    return rows, {
        f"{period}:{number}:{','.join(sorted(cams))}"
        for (period, number), cams in candidates.items()
    }


def _read_train_annotations(
    zf: zipfile.ZipFile, member: str, event: str
) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Read the single train-event annotation file; test files are never opened."""
    records: list[dict[str, Any]] = []
    labels: Counter[str] = Counter()
    with (
        zf.open(member) as binary,
        io.TextIOWrapper(binary, encoding="utf-8-sig", newline="") as text,
    ):
        reader = csv.DictReader(text)
        required = {
            "dataset_type",
            "event",
            "period",
            "fragment_number",
            "camera_selected",
            "offsets",
        }
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"missing annotation columns in {member}")
        for row in reader:
            if row["dataset_type"] != "train":
                raise ValueError(f"non-train annotation row in train event file {member}")
            if row["event"] not in {event, f"{event}_filtered"}:
                raise ValueError(f"event mismatch in train annotations {member}")
            choices = json.loads(row["offsets"])
            label = row["camera_selected"]
            if not isinstance(choices, dict) or label not in choices:
                raise ValueError(f"selected camera is absent from choices in {member}")
            labels[label] += 1
            records.append(
                {
                    "event": event,
                    "period": str(row["period"]),
                    "fragment_number": str(row["fragment_number"]),
                    "camera_selected": label,
                    "choice_ids": sorted(choices),
                }
            )
    return records, labels


def audit_archive(archive: Path) -> dict[str, Any]:
    hashes = file_hashes(archive)
    if hashes["md5"] != EXPECTED_MD5:
        raise ValueError("MUVS archive MD5 does not match the pinned Zenodo record")

    with zipfile.ZipFile(archive) as zf:
        members = set(zf.namelist())
        train_members = sorted(
            name
            for name in members
            if name.startswith(TRAIN_PREFIX) and name.endswith("_FRAGMENTS.csv")
        )
        test_members = sorted(
            name
            for name in members
            if name.startswith(TEST_PREFIX) and name.endswith("_FRAGMENTS.csv")
        )
        if not train_members or not test_members:
            raise ValueError("explicit train and test fragment directories are required")
        train_events = [_event_from_fragment_path(name) for name in train_members]
        test_events = [_event_from_fragment_path(name) for name in test_members]
        if set(train_events) & set(test_events):
            raise ValueError("event filenames overlap between train and test")

        all_rows: list[dict[str, str]] = []
        event_rows: dict[str, list[dict[str, str]]] = {}
        fragment_candidates: dict[tuple[str, str, str], set[str]] = defaultdict(set)
        for member in train_members:
            event = _event_from_fragment_path(member)
            rows, _ = _read_train_fragment(zf, member)
            event_rows[event] = rows
            all_rows.extend(rows)
            for row in rows:
                match = re.match(r"^(\d+)_cam_", row["fragment_id"])
                fragment_candidates[(event, row["period"], match.group(1))].add(row["camera_id"])

        annotations: list[dict[str, Any]] = []
        label_counts: Counter[str] = Counter()
        event_label_counts: dict[str, Counter[str]] = {}
        for event in train_events:
            member = f"{ANNOTATION_PREFIX}{event}_ANNOTATIONS.csv"
            if member not in members:
                raise ValueError(f"missing train-event annotation file: {member}")
            records, counts = _read_train_annotations(zf, member, event)
            event_label_counts[event] = counts
            label_counts.update(counts)
            annotations.extend(records)

        joined = 0
        candidate_mismatches = 0
        for row in annotations:
            key = (row["event"], row["period"], row["fragment_number"])
            candidates = fragment_candidates.get(key)
            if candidates is None:
                continue
            joined += 1
            if set(row["choice_ids"]) != candidates or row["camera_selected"] not in candidates:
                candidate_mismatches += 1
        if annotations and joined == 0:
            raise ValueError("no train annotations matched train fragment groups")

        sensor_nonempty = Counter()
        for row in all_rows:
            for column in SENSOR_COLUMNS:
                if row.get(column, "").strip():
                    sensor_nonempty[column] += 1

        per_event = {}
        for event in train_events:
            rows = event_rows[event]
            fragments: dict[tuple[str, str], set[str]] = defaultdict(set)
            for row in rows:
                match = re.match(r"^(\d+)_cam_", row["fragment_id"])
                fragments[(row["period"], match.group(1))].add(row["camera_id"])
            per_event[event] = {
                "sport": rows[0]["sport_genre"],
                "camera_rows": len(rows),
                "fragments": len(fragments),
                "fragment_camera_count_distribution": dict(
                    Counter(str(len(cameras)) for cameras in fragments.values())
                ),
                "selected_camera_labels": dict(event_label_counts[event]),
            }

    return {
        "status": "TRAIN_METADATA_PREFLIGHT_ONLY_NOT_MODEL_ADMISSION",
        "source": {
            "dataset": "MUVS: Multi-View User-Generated Sports Video and Sensor Data",
            "zenodo_record": 20708683,
            "version": "1.0",
            "declared_license": "CC-BY-4.0",
            "archive_bytes": archive.stat().st_size,
            "archive_hashes": hashes,
        },
        "split": {
            "train_event_count": len(train_events),
            "train_events": train_events,
            "test_event_count": len(test_events),
            "test_event_ids_only": test_events,
            "event_filename_overlap": 0,
        },
        "train_only": {
            "fragment_camera_rows": len(all_rows),
            "annotation_rows": len(annotations),
            "matched_annotation_fragments": joined,
            "candidate_set_mismatches": candidate_mismatches,
            "sports": dict(Counter(row["sport_genre"] for row in all_rows)),
            "selected_camera_labels": dict(label_counts),
            "sensor_nonempty_row_counts": dict(sensor_nonempty),
            "events": per_event,
        },
        "media": {
            "video_bytes_not_downloaded": True,
            "official_full_video_estimate_bytes": 164_900_000_000,
            "model_or_features_loaded": False,
        },
        "limits": [
            "Only 17 source events; fragments are not independent groups.",
            "Test contents were not opened; only test event filenames were read.",
            "Participant independence and sensor necessity remain unverified.",
            "This narrow camera-choice task is not a general Omni Decision benchmark.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = audit_archive(args.archive)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
