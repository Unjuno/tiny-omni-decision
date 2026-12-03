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

RECORD_ID = 3697806
DOI = "10.5281/zenodo.3697806"
VERSION = "2.0.0"
LICENSE = "cc-by-4.0"
EXPECTED_ARCHIVES = {
    "Scenario1AudioAnnotations.zip": (14_482, "14237ca239e79b63e1d075c89955762d", "audio"),
    "Scenario1VideoAnnotations.zip": (123_402, "af84f0546b63b613bd9ebb6d77c01963", "video"),
    "Scenario2AudioAnnotations.zip": (11_821, "fca4487bd6d51b5a9fd76ef914d9867a", "audio"),
    "Scenario2VideoAnnotations.zip": (253_584, "737a5438c999d510ee466a33eac5bba9", "video"),
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_record(record: dict[str, Any]) -> dict[str, Any]:
    metadata = record.get("metadata", {})
    if record.get("id") != RECORD_ID or metadata.get("doi") != DOI:
        raise ValueError("Zenodo record ID/DOI does not match the pinned ToCaDa release")
    if metadata.get("version") != VERSION or metadata.get("license", {}).get("id") != LICENSE:
        raise ValueError("Zenodo version/license differs from the pinned ToCaDa release")
    files = {item.get("key"): item for item in record.get("files", [])}
    for name, (size, md5, _kind) in EXPECTED_ARCHIVES.items():
        item = files.get(name)
        if item is None or item.get("size") != size or item.get("checksum") != f"md5:{md5}":
            raise ValueError(f"Zenodo file metadata differs from the pin: {name}")
    return {
        "record_id": record["id"],
        "doi": metadata["doi"],
        "version": metadata["version"],
        "license": metadata["license"]["id"],
    }


def parse_audio_annotations(text: str) -> dict[str, Any]:
    valid = []
    labels: Counter[str] = Counter()
    annotation_rows = 0
    malformed_rows = 0
    invalid_timestamp_rows = 0
    reversed_intervals = 0
    for row in csv.reader(io.StringIO(text), delimiter="\t"):
        if not row or not any(value.strip() for value in row):
            continue
        if len(row) < 3:
            malformed_rows += 1
            continue
        annotation_rows += 1
        label = "\t".join(row[2:]).strip()
        labels[label] += 1
        try:
            start, end = float(row[0]), float(row[1])
        except ValueError:
            invalid_timestamp_rows += 1
            continue
        if end < start:
            reversed_intervals += 1
            continue
        valid.append((start, end, label))
    return {
        "valid_events": valid,
        "labels": labels,
        "annotation_rows": annotation_rows,
        "malformed_rows": malformed_rows,
        "invalid_timestamp_rows": invalid_timestamp_rows,
        "reversed_intervals": reversed_intervals,
    }


def classify_audio_object_links(
    audio_objects: list[Any], visual_objects: list[Any]
) -> dict[str, int]:
    visual_ids = {
        json.dumps(item["id"], sort_keys=True, separators=(",", ":"))
        for item in visual_objects
        if isinstance(item, dict) and "id" in item
    }
    counts = {"linked": 0, "empty_id": 0, "unresolved_id": 0}
    for item in audio_objects:
        if not isinstance(item, dict):
            counts["unresolved_id"] += 1
            continue
        raw_ids = item.get("id")
        ids = raw_ids if isinstance(raw_ids, list) else [raw_ids]
        ids = [value for value in ids if value not in (None, "")]
        if not ids:
            counts["empty_id"] += 1
            continue
        normalized = [json.dumps(value, sort_keys=True, separators=(",", ":")) for value in ids]
        key = "linked" if all(value in visual_ids for value in normalized) else "unresolved_id"
        counts[key] += 1
    return counts


def _scenario_and_camera(member_name: str) -> tuple[str, str]:
    stem = Path(member_name).stem.removeprefix("bbox")
    match = re.fullmatch(r"(F[12])C(\d+)", stem)
    return match.groups() if match else ("unknown", "unknown")


def screen(input_dir: Path, api_record_path: Path) -> dict[str, Any]:
    record_bytes = api_record_path.read_bytes()
    record = json.loads(record_bytes)
    pin = validate_record(record)
    scenarios: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "audio_files": set(),
            "video_files": set(),
            "audio_annotation_rows": 0,
            "valid_audio_events": 0,
            "audio_labels": Counter(),
            "malformed_audio_rows": 0,
            "invalid_audio_timestamp_rows": 0,
            "reversed_audio_intervals": 0,
            "visual_objects": 0,
            "video_files_with_audioObj": 0,
            "audio_object_links": Counter(),
        }
    )
    archive_receipts = []
    for name, (expected_size, expected_md5, kind) in EXPECTED_ARCHIVES.items():
        path = input_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"missing pinned annotation archive: {name}")
        if path.stat().st_size != expected_size:
            raise ValueError(f"annotation archive size mismatch: {name}")
        md5 = hashlib.md5(path.read_bytes()).hexdigest()
        if md5 != expected_md5:
            raise ValueError(f"annotation archive MD5 mismatch: {name}")
        archive_receipts.append(
            {"file": name, "size_bytes": expected_size, "md5": md5, "sha256": _sha256_file(path)}
        )
        with zipfile.ZipFile(path) as archive:
            for member in archive.namelist():
                if kind == "audio" and member.lower().endswith(".txt"):
                    scenario, camera = _scenario_and_camera(member)
                    parsed = parse_audio_annotations(
                        archive.read(member).decode("utf-8-sig", "replace")
                    )
                    target = scenarios[scenario]
                    target["audio_files"].add(camera)
                    target["audio_annotation_rows"] += parsed["annotation_rows"]
                    target["valid_audio_events"] += len(parsed["valid_events"])
                    target["audio_labels"].update(parsed["labels"])
                    target["malformed_audio_rows"] += parsed["malformed_rows"]
                    target["invalid_audio_timestamp_rows"] += parsed["invalid_timestamp_rows"]
                    target["reversed_audio_intervals"] += parsed["reversed_intervals"]
                elif kind == "video" and member.lower().endswith(".json"):
                    scenario, camera = _scenario_and_camera(member)
                    data = json.loads(archive.read(member))
                    visuals = data.get("visualObj", [])
                    sounds = data.get("audioObj", [])
                    if not isinstance(visuals, list) or not isinstance(sounds, list):
                        raise ValueError(f"invalid annotation lists in {member}")
                    target = scenarios[scenario]
                    target["video_files"].add(camera)
                    target["visual_objects"] += len(visuals)
                    target["video_files_with_audioObj"] += bool(sounds)
                    target["audio_object_links"].update(
                        classify_audio_object_links(sounds, visuals)
                    )
    scenario_receipts = {}
    for scenario, values in sorted(scenarios.items()):
        audio_cameras = values["audio_files"]
        video_cameras = values["video_files"]
        scenario_receipts[scenario] = {
            "audio_files": len(audio_cameras),
            "video_files": len(video_cameras),
            "camera_id_intersection": len(audio_cameras & video_cameras),
            "audio_annotation_rows": values["audio_annotation_rows"],
            "valid_audio_events": values["valid_audio_events"],
            "audio_labels": dict(sorted(values["audio_labels"].items())),
            "malformed_audio_rows": values["malformed_audio_rows"],
            "invalid_audio_timestamp_rows": values["invalid_audio_timestamp_rows"],
            "reversed_audio_intervals": values["reversed_audio_intervals"],
            "visual_objects": values["visual_objects"],
            "video_files_with_audioObj": values["video_files_with_audioObj"],
            "audio_object_links": dict(sorted(values["audio_object_links"].items())),
        }
    return {
        "format": "tocada_zenodo_av_metadata_screen_v1",
        "status": "SCREEN_ONLY_NOT_ADMITTED",
        "source": pin,
        "zenodo_api_metadata_sha256": hashlib.sha256(record_bytes).hexdigest(),
        "annotation_archives": archive_receipts,
        "scenario_summary": scenario_receipts,
        "independent_scripted_scenario_groups": len(
            {key for key in scenario_receipts if key in {"F1", "F2"}}
        ),
        "media_downloaded_or_opened": False,
        "annotation_metadata_opened": True,
        "model_or_features_used": False,
        "model_fit_or_evaluation": False,
        "gpu_used": False,
        "decision": (
            "Not admitted for independent R2 quality/fusion: camera files are grouped into "
            "two shared scripted scenarios; actor IDs are unavailable; explicit "
            "audio-to-visible-object links occur in only two scenario-F1 files; "
            "and two F2 sound intervals have reversed endpoints."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit ToCaDa annotations without loading media.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--api-record", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    result = screen(args.input_dir, args.api_record)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
