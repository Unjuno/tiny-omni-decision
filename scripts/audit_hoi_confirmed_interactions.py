"""Audit Hoi! confirmed interaction labels and group support, without media."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import urllib.request
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DATASET_VERSION = "1"
METADATA_URL = (
    "https://bonndata.uni-bonn.de/api/datasets/:persistentId/"
    "?persistentId=doi%3A10.60507%2FFK2%2FQODWTV"
)
DATAFILE_URL = "https://bonndata.uni-bonn.de/api/access/datafile/{file_id}"
MAX_METADATA_FILE_BYTES = 256_000
MAX_CONCURRENT_DOWNLOADS = 8
MODE_NAMES = {"gripper", "hand", "umi", "wrist"}
ANNOTATION_NAME = re.compile(
    r"^interaction_splitting_info_(?P<indices>[0-9-]+)_confirmed(?:-[0-9]+)?\.json$"
)


def parse_indices(filename: str) -> set[int]:
    """Expand the publisher's inclusive range or explicit index-list suffix."""
    match = ANNOTATION_NAME.fullmatch(filename)
    if match is None:
        raise ValueError(f"unexpected confirmed annotation filename: {filename}")
    values = [int(value) for value in match.group("indices").split("-")]
    if len(values) == 2:
        if values[1] < values[0]:
            raise ValueError(f"descending interaction index range: {filename}")
        return set(range(values[0], values[1] + 1))
    return set(values)


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize confirmed label windows, deduplicated by scene/index.

    A scene/index is only a candidate articulated-part group. This function
    deliberately does not call it an independent person or object identity.
    """
    by_mode_groups: dict[str, set[str]] = {mode: set() for mode in MODE_NAMES}
    by_mode_windows: Counter[str] = Counter()
    by_mode_labels: dict[str, Counter[str]] = defaultdict(Counter)
    by_mode_source_files: Counter[str] = Counter()
    all_groups: set[str] = set()
    all_labels: Counter[str] = Counter()
    payload_hashes: list[dict[str, Any]] = []
    exact_duplicate_copies: list[dict[str, str]] = []
    invalid_timestamp_intervals: list[str] = []
    nonpositive_durations: list[str] = []
    duration_mismatches: list[str] = []
    unresolved_identity_windows: list[str] = []

    seen_file_paths: set[str] = set()
    logical_annotation_hashes: dict[str, str] = {}
    for record in records:
        directory = str(record["directory"])
        filename = str(record["filename"])
        payload = record["payload"]
        if not isinstance(payload, bytes):
            raise TypeError("annotation payload must be bytes")
        if len(payload) > MAX_METADATA_FILE_BYTES:
            raise ValueError(f"metadata file exceeds safety bound: {directory}/{filename}")
        path_key = f"{directory}/{filename}"
        if path_key in seen_file_paths:
            raise ValueError(f"duplicate confirmed annotation path: {path_key}")
        seen_file_paths.add(path_key)

        parts = directory.split("/")
        if len(parts) != 2 or parts[1] not in MODE_NAMES:
            raise ValueError(f"unexpected annotation directory: {directory}")
        scene, mode = parts
        allowed_indices = parse_indices(filename)
        content = json.loads(payload)
        if not isinstance(content, dict) or not content:
            raise ValueError(f"empty or invalid confirmed annotation: {path_key}")
        digest = hashlib.sha256(payload).hexdigest()
        payload_hashes.append(
            {
                "path": path_key,
                "bytes": len(payload),
                "sha256": digest,
            }
        )
        suffix = ANNOTATION_NAME.fullmatch(filename)
        assert suffix is not None
        logical_key = f"{directory}/interaction_splitting_info_{suffix.group('indices')}"
        if logical_key in logical_annotation_hashes:
            if logical_annotation_hashes[logical_key] != digest:
                raise ValueError(f"conflicting confirmed annotation copies: {logical_key}")
            exact_duplicate_copies.append(
                {"duplicate_path": path_key, "logical_path": logical_key, "sha256": digest}
            )
            continue
        logical_annotation_hashes[logical_key] = digest
        by_mode_source_files[mode] += 1

        for window_name, item in content.items():
            if not isinstance(item, dict):
                raise ValueError(f"invalid window entry {path_key}:{window_name}")
            start_ns = int(item["start_ns"])
            end_ns = int(item["end_ns"])
            duration_s = float(item["duration_s"])
            label = str(item["single_word_description"]).strip().lower()
            if label in {"open", "close"}:
                by_mode_windows[mode] += 1
                by_mode_labels[mode][label] += 1
                all_labels[label] += 1
            else:
                all_labels[label] += 1
                by_mode_labels[mode][label] += 1
            if start_ns >= end_ns:
                invalid_timestamp_intervals.append(f"{path_key}:{window_name}")
            elif duration_s <= 0:
                nonpositive_durations.append(f"{path_key}:{window_name}")
            elif abs(duration_s - (end_ns - start_ns) / 1_000_000_000) > 0.05:
                duration_mismatches.append(f"{path_key}:{window_name}")
            if item.get("index") is None:
                unresolved_identity_windows.append(f"{path_key}:{window_name}")
                continue
            index = int(item["index"])
            if index not in allowed_indices:
                raise ValueError(f"window index outside filename range: {path_key}:{window_name}")
            group = f"{scene}/{index}"
            all_groups.add(group)
            by_mode_groups[mode].add(group)

    modes_with_groups = [mode for mode in sorted(MODE_NAMES) if by_mode_groups[mode]]
    intersections: dict[str, int] = {}
    for left_idx, left in enumerate(modes_with_groups):
        for right in modes_with_groups[left_idx + 1 :]:
            intersections[f"{left}&{right}"] = len(
                by_mode_groups[left] & by_mode_groups[right]
            )

    return {
        "confirmed_annotation_files": len(records),
        "confirmed_annotation_bytes": sum(item["bytes"] for item in payload_hashes),
        "annotation_file_sha256": payload_hashes,
        "unique_logical_annotation_sets": len(logical_annotation_hashes),
        "exact_duplicate_annotation_copies": exact_duplicate_copies,
        "unique_scene_index_candidate_groups": len(all_groups),
        "candidate_scene_index_group_keys": sorted(all_groups),
        "group_identity_note": (
            "scene/index pairs identify candidate articulated parts; they do not prove "
            "independent people, unique physical objects, or cross-embodiment independence"
        ),
        "label_window_counts": dict(sorted(all_labels.items())),
        "label_windows_without_group_identity": len(unresolved_identity_windows),
        "unresolved_identity_window_ids": unresolved_identity_windows,
        "by_manipulation_mode": {
            mode: {
                "confirmed_files": by_mode_source_files[mode],
                "candidate_scene_index_groups": len(by_mode_groups[mode]),
                "label_windows": by_mode_windows[mode],
                "label_window_counts": dict(sorted(by_mode_labels[mode].items())),
            }
            for mode in sorted(MODE_NAMES)
        },
        "pairwise_mode_group_intersections": dict(sorted(intersections.items())),
        "invalid_timestamp_intervals": invalid_timestamp_intervals,
        "nonpositive_duration_windows": nonpositive_durations,
        "duration_mismatch_windows": duration_mismatches,
    }


def summarize_scene_joint_metadata(
    scene_records: list[dict[str, Any]], group_keys: list[str]
) -> dict[str, Any]:
    """Join scene/index annotation groups to publisher object-joint metadata."""
    joint_types_by_group: dict[str, str] = {}
    file_hashes: list[dict[str, Any]] = []
    all_joint_types: Counter[str] = Counter()
    scene_names: set[str] = set()

    for record in scene_records:
        scene = str(record["scene"])
        filename = str(record["filename"])
        payload = record["payload"]
        if not isinstance(payload, bytes) or len(payload) > MAX_METADATA_FILE_BYTES:
            raise ValueError(f"invalid or oversized scene metadata file: {scene}/{filename}")
        if filename != f"{scene}.json":
            raise ValueError(f"scene metadata filename mismatch: {scene}/{filename}")
        if scene in scene_names:
            raise ValueError(f"duplicate scene joint metadata: {scene}")
        scene_names.add(scene)
        content = json.loads(payload)
        if not isinstance(content, dict):
            raise ValueError(f"scene joint metadata is not an object: {scene}/{filename}")
        file_hashes.append(
            {
                "path": f"{scene}/leica/{filename}",
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
        for raw_index, item in content.items():
            if not isinstance(item, dict):
                raise ValueError(f"invalid joint metadata: {scene}/{raw_index}")
            index = int(raw_index)
            joint_type = str(item.get("type", "")).strip().lower()
            if joint_type not in {"prismatic", "revolute"}:
                raise ValueError(f"unknown Hoi! articulation type: {scene}/{raw_index}")
            joint_types_by_group[f"{scene}/{index}"] = joint_type
            all_joint_types[joint_type] += 1

    candidate_types: Counter[str] = Counter()
    unmatched_groups: list[str] = []
    for group in group_keys:
        joint_type = joint_types_by_group.get(group)
        if joint_type is None:
            unmatched_groups.append(group)
        else:
            candidate_types[joint_type] += 1

    return {
        "scene_joint_metadata_files": len(scene_records),
        "scene_joint_metadata_bytes": sum(item["bytes"] for item in file_hashes),
        "scene_joint_metadata_sha256": file_hashes,
        "scene_count": len(scene_names),
        "all_scene_joint_type_counts": dict(sorted(all_joint_types.items())),
        "confirmed_candidate_group_joint_type_counts": dict(sorted(candidate_types.items())),
        "confirmed_candidate_groups_without_joint_metadata": unmatched_groups,
    }


def _fetch_datafile(file_id: int) -> bytes:
    request = urllib.request.Request(
        DATAFILE_URL.format(file_id=file_id),
        headers={"User-Agent": "tiny-omni-decision-source-screen/1"},
    )
    with urllib.request.urlopen(request, timeout=45) as response:
        data = response.read(MAX_METADATA_FILE_BYTES + 1)
    if not data:
        raise ValueError(f"confirmed metadata file {file_id} returned an empty body")
    if len(data) > MAX_METADATA_FILE_BYTES:
        raise ValueError(f"metadata file {file_id} exceeds safety bound")
    return data


def fetch_audit() -> dict[str, Any]:
    request = urllib.request.Request(
        METADATA_URL,
        headers={"User-Agent": "tiny-omni-decision-source-screen/1"},
    )
    with urllib.request.urlopen(request, timeout=45) as response:
        metadata_payload = response.read(16_000_001)
    if len(metadata_payload) > 16_000_000:
        raise ValueError("Hoi! metadata response exceeded safety bound")
    dataset = json.loads(metadata_payload)
    latest = dataset["data"]["latestVersion"]
    version = str(latest["versionNumber"])
    if version != DATASET_VERSION:
        raise ValueError(f"unexpected Hoi! dataset version: {version}")

    selected = [
        entry
        for entry in latest["files"]
        if ANNOTATION_NAME.fullmatch(str(entry["dataFile"]["filename"]))
    ]
    if not selected:
        raise ValueError("no confirmed interaction annotations found")
    scene_entries = [
        entry
        for entry in latest["files"]
        if str(entry.get("directoryLabel", "")).endswith("/leica")
        and str(entry["dataFile"]["filename"])
        == f"{str(entry.get('directoryLabel', '')).split('/')[0]}.json"
    ]
    if not scene_entries:
        raise ValueError("no per-scene joint metadata found")
    if any(int(entry["dataFile"]["filesize"]) > MAX_METADATA_FILE_BYTES for entry in selected):
        raise ValueError("publisher metadata lists a confirmed annotation above the size bound")
    nonempty = [entry for entry in selected if int(entry["dataFile"]["filesize"]) > 0]
    empty = [entry for entry in selected if int(entry["dataFile"]["filesize"]) == 0]

    download_entries = nonempty + scene_entries
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_CONCURRENT_DOWNLOADS) as executor:
        payloads = list(
            executor.map(
                _fetch_datafile,
                [int(entry["dataFile"]["id"]) for entry in download_entries],
            )
        )

    records = [
        {
            "directory": str(entry.get("directoryLabel", "")),
            "filename": str(entry["dataFile"]["filename"]),
            "payload": payload,
        }
        for entry, payload in zip(nonempty, payloads[: len(nonempty)], strict=True)
    ]
    empty_files = [
        {
            "id": int(entry["dataFile"]["id"]),
            "directory": str(entry.get("directoryLabel", "")),
            "filename": str(entry["dataFile"]["filename"]),
            "catalog_bytes": int(entry["dataFile"]["filesize"]),
        }
        for entry in empty
    ]
    summary = summarize_records(records)
    scene_records = [
        {
            "scene": str(entry.get("directoryLabel", "")).split("/")[0],
            "filename": str(entry["dataFile"]["filename"]),
            "payload": payload,
        }
        for entry, payload in zip(scene_entries, payloads[len(nonempty) :], strict=True)
    ]
    summary["scene_joint_metadata"] = summarize_scene_joint_metadata(
        scene_records, summary["candidate_scene_index_group_keys"]
    )
    summary.update(
        {
            "dataset_id": "Hoi! Bonn Dataverse doi:10.60507/FK2/QODWTV",
            "dataset_version": version,
            "confirmed_annotation_files_listed": len(selected),
            "confirmed_annotation_files_zero_bytes": empty_files,
            "confirmed_annotation_files_nonempty_and_audited": len(records),
            "dataset_metadata_response_bytes": len(metadata_payload),
            "dataset_metadata_response_sha256": hashlib.sha256(metadata_payload).hexdigest(),
            "audit_scope": (
                "confirmed interaction-window JSON annotations only; no media, "
                "sensor streams, or model outputs"
            ),
            "retrieved_at_utc": datetime.now(UTC).isoformat(),
        }
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = fetch_audit()
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
