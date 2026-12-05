"""Audit the pinned Zenodo ADL audio/vibration source without fitting models."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import stat
import tempfile
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath
from statistics import median
from typing import Any

ARCHIVE_NAME = re.compile(r"^(?P<class_id>\d{2})_.+\.zip$")
DEVICE_NAME = re.compile(r"^(?P<class_name>\d{2}_.+)_multisensor-(?P<device>[1-5])\.hdf5$")
REQUIRED_METADATA = ("timestamp", "trial", "participant")
REQUIRED_SIGNAL_DATASETS = ("audio", "vibration-x", "vibration-y", "vibration-z")
MISSING_SCALAR_DATASETS = (
    "temperature",
    "humidity",
    "pressure",
    "air_quality_index",
    "volatile_organic_compounds",
    "co2_equivalent",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def summarize_device_metadata(devices: list[dict[str, list[Any]]]) -> dict[str, Any]:
    """Validate one row per trial across devices and summarize group alignment."""
    if len(devices) != 5:
        raise ValueError(f"Expected five device files, got {len(devices)}")
    for index, device in enumerate(devices, start=1):
        missing = set(REQUIRED_METADATA) - set(device)
        if missing:
            raise ValueError(f"Device {index} lacks metadata: {sorted(missing)}")
        lengths = {len(device[key]) for key in REQUIRED_METADATA}
        if len(lengths) != 1:
            raise ValueError(f"Device {index} metadata row counts differ")
        row_count = next(iter(lengths))
        if row_count == 0:
            raise ValueError(f"Device {index} contains no rows")
        if not all(math.isfinite(float(value)) for value in device["timestamp"]):
            raise ValueError(f"Device {index} has non-finite timestamps")
        if len(set(zip(device["participant"], device["trial"], strict=True))) != next(
            iter(lengths)
        ):
            raise ValueError(f"Device {index} repeats a participant/trial pair")
        if len(set(device["trial"])) != row_count:
            raise ValueError(f"Device {index} repeats a trial ID")

    reference = devices[0]
    rows = len(reference["trial"])
    for index, device in enumerate(devices[1:], start=2):
        for key in ("participant", "trial"):
            if device[key] != reference[key]:
                raise ValueError(f"Device {index} {key} order differs from device 1")

    timestamp_deltas = [
        abs(float(device_time) - float(reference_time))
        for device in devices[1:]
        for device_time, reference_time in zip(
            device["timestamp"], reference["timestamp"], strict=True
        )
    ]
    participant_counts = Counter(reference["participant"])
    return {
        "rows_per_device": [rows] * 5,
        "unique_trials": len(set(reference["trial"])),
        "participant_counts": {
            str(key): count for key, count in sorted(participant_counts.items())
        },
        "participant_trial_groups": len(
            set(zip(reference["participant"], reference["trial"], strict=True))
        ),
        "timestamp_offset_seconds": {
            "median_abs": median(timestamp_deltas) if timestamp_deltas else 0.0,
            "max_abs": max(timestamp_deltas, default=0.0),
        },
    }


def _load_hdf5_metadata(path: Path) -> tuple[dict[str, list[Any]], dict[str, Any]]:
    try:
        import h5py
    except ImportError as error:  # pragma: no cover - exercised by CLI environment
        raise RuntimeError("h5py is required for HDF5 source auditing") from error

    metadata: dict[str, list[Any]] = {}
    summary: dict[str, Any] = {"file": path.name, "datasets": {}, "missing_scalars": {}}
    with h5py.File(path, "r") as handle:
        for name in REQUIRED_METADATA:
            if name not in handle:
                raise ValueError(f"{path.name} lacks required dataset {name}")
            metadata[name] = handle[name][()].tolist()
        row_count = len(metadata["trial"])
        for name in REQUIRED_SIGNAL_DATASETS:
            if name not in handle:
                raise ValueError(f"{path.name} lacks required signal {name}")
            dataset = handle[name]
            if dataset.shape[0] != row_count:
                raise ValueError(f"{path.name} {name} row count differs from metadata")
            summary["datasets"][name] = {"rows": int(dataset.shape[0]), "dtype": str(dataset.dtype)}
        for name in MISSING_SCALAR_DATASETS:
            if name not in handle:
                continue
            values = handle[name][()].tolist()
            if values and isinstance(values[0], float):
                missing = sum(not math.isfinite(value) for value in values)
            else:
                missing = sum(value == -1 for value in values)
            summary["missing_scalars"][name] = missing
        if "vibration_sample_rate" in handle:
            rates = [float(value) for value in handle["vibration_sample_rate"][()].tolist()]
            summary["vibration_sample_rate_hz"] = {
                "min": min(rates),
                "median": sorted(rates)[len(rates) // 2],
                "max": max(rates),
            }
    return metadata, summary


def audit_archive(
    archive: Path, expected: dict[str, Any], verified: dict[str, Any]
) -> dict[str, Any]:
    name_match = ARCHIVE_NAME.fullmatch(archive.name)
    if name_match is None:
        raise ValueError(f"Unexpected archive name: {archive.name}")
    if verified.get("status") != "verified":
        raise ValueError(f"Archive has no successful verification receipt: {archive.name}")
    actual_size = archive.stat().st_size
    actual_sha256 = sha256_file(archive)
    if actual_size != int(expected["size"]):
        raise ValueError(f"Official size mismatch for {archive.name}")
    if actual_size != int(verified["bytes"]) or actual_sha256 != verified["sha256"]:
        raise ValueError(f"Download receipt mismatch for {archive.name}")
    expected_md5 = expected["checksum"].removeprefix("md5:").lower()
    if (
        verified["official_md5"].lower() != expected_md5
        or verified["actual_md5"].lower() != expected_md5
    ):
        raise ValueError(f"Official MD5 mismatch in receipt for {archive.name}")

    with tempfile.TemporaryDirectory(prefix="adl-hdf5-audit-", dir=archive.parent) as temp_name:
        temp_root = Path(temp_name)
        device_metadata = []
        device_summaries = []
        with zipfile.ZipFile(archive) as zipped:
            hdf5_members = sorted(
                (info for info in zipped.infolist() if info.filename.endswith(".hdf5")),
                key=lambda info: info.filename,
            )
            if len(hdf5_members) != 5:
                raise ValueError(f"{archive.name} must contain five HDF5 files")
            seen_devices = set()
            for member in hdf5_members:
                member_path = PurePosixPath(member.filename)
                if (
                    member_path.is_absolute()
                    or ".." in member_path.parts
                    or len(member_path.parts) != 2
                ):
                    raise ValueError(f"Unsafe archive member: {member.filename}")
                if stat.S_ISLNK(member.external_attr >> 16):
                    raise ValueError(f"Symbolic link is not allowed: {member.filename}")
                match = DEVICE_NAME.fullmatch(member_path.name)
                if (
                    match is None
                    or match["class_name"] != member_path.parts[0]
                    or not archive.name.startswith(f"{member_path.parts[0]}.zip")
                ):
                    raise ValueError(f"Unexpected HDF5 member name: {member.filename}")
                device_id = int(match["device"])
                if device_id in seen_devices:
                    raise ValueError(f"Duplicate multisensor file: {member.filename}")
                seen_devices.add(device_id)
                target = temp_root / member_path.name
                with zipped.open(member) as source, target.open("wb") as destination:
                    while block := source.read(1024 * 1024):
                        destination.write(block)
                metadata, summary = _load_hdf5_metadata(target)
                summary["device_id"] = device_id
                summary["hdf5_crc32"] = f"{member.CRC:08x}"
                summary["uncompressed_bytes"] = member.file_size
                device_metadata.append(metadata)
                device_summaries.append(summary)
        alignment = summarize_device_metadata(device_metadata)

    participant_ids = set(device_metadata[0]["participant"])
    if archive.name.startswith("00_"):
        if participant_ids != {999}:
            raise ValueError("No-activity class must use the documented participant ID 999")
    elif 999 in participant_ids:
        raise ValueError(f"Participant sentinel 999 appeared in activity class {archive.name}")

    return {
        "archive": archive.name,
        "activity_label_source": (
            "official activity ID/name from archive path; not a signal feature"
        ),
        "archive_bytes": actual_size,
        "archive_sha256": actual_sha256,
        "archive_official_md5": expected_md5,
        "activity_instances": alignment["rows_per_device"][0],
        "alignment": alignment,
        "devices": sorted(device_summaries, key=lambda value: value["device_id"]),
    }


def audit_source(
    archive_dir: Path,
    record_path: Path,
    history_path: Path,
    allow_incomplete: bool = False,
) -> dict[str, Any]:
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if record.get("id") != 7937591 or record["metadata"]["license"]["id"] != "cc-by-4.0":
        raise ValueError("Unexpected Zenodo record or license")
    expected_files = {
        item["key"]: item
        for item in record["files"]
        if ARCHIVE_NAME.fullmatch(item["key"])
    }
    if len(expected_files) != 25:
        raise ValueError(f"Expected 25 class archives, got {len(expected_files)}")
    verified = {
        json.loads(line)["key"]: json.loads(line)
        for line in history_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    result_archives = []
    missing = []
    for name, expected in sorted(expected_files.items()):
        archive = archive_dir / name
        if not archive.exists():
            missing.append(name)
            continue
        if name not in verified:
            raise ValueError(f"Missing verification history for {name}")
        result_archives.append(audit_archive(archive, expected, verified[name]))
    if missing and not allow_incomplete:
        raise ValueError(f"Incomplete source; missing {len(missing)} archives: {missing}")

    class_counts = {item["archive"]: item["activity_instances"] for item in result_archives}
    participant_class_counts: Counter[str] = Counter()
    for item in result_archives:
        for participant, count in item["alignment"]["participant_counts"].items():
            if participant != "999":
                participant_class_counts[participant] += int(count > 0)
    return {
        "schema_version": 1,
        "purpose": "Pinned source/data-quality audit only; not model quality or fit admission",
        "zenodo_record_id": 7937591,
        "zenodo_version": record["metadata"].get("version"),
        "license": "CC-BY-4.0",
        "record_metadata_sha256": sha256_file(record_path),
        "verified_class_archives": len(result_archives),
        "missing_class_archives": missing,
        "activity_instances_by_class": class_counts,
        "total_activity_instances_in_audited_archives": sum(class_counts.values()),
        "unique_human_participants": sorted(
            {
            participant
            for item in result_archives
            for participant in item["alignment"]["participant_counts"]
            if participant != "999"
            }
        ),
        "activity_classes_per_participant": dict(sorted(participant_class_counts.items())),
        "archives": result_archives,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_dir", type=Path)
    parser.add_argument("record_json", type=Path)
    parser.add_argument("download_history_jsonl", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    result = audit_source(
        args.archive_dir,
        args.record_json,
        args.download_history_jsonl,
        allow_incomplete=args.allow_incomplete,
    )
    result["audit_script_sha256"] = sha256_file(Path(__file__))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in result if key != "archives"}, indent=2))


if __name__ == "__main__":
    main()
