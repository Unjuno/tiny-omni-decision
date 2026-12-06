"""Download and inspect only Hoi! 3D-instance annotation ZIPs and JSON members."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

try:
    from scripts.audit_hoi_multimodal_manifest import MANIFEST_URL, audit_manifest_bytes
except ModuleNotFoundError:
    from audit_hoi_multimodal_manifest import MANIFEST_URL, audit_manifest_bytes


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def parse_instances_zip(payload: bytes) -> dict[str, Any]:
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        members = [
            name for name in archive.namelist()
            if name.endswith("/instances.json") and "instance_annotations_3d/" in name
        ]
        if len(members) != 1:
            raise ValueError(f"expected one 3D instances.json; found {len(members)}")
        metadata_bytes = archive.read(members[0])
    metadata = json.loads(metadata_bytes)
    items = metadata.get("items")
    if not isinstance(items, list) or metadata.get("num_instances") != len(items):
        raise ValueError("invalid instance count or items")
    if any(not isinstance(item, dict) or not isinstance(item.get("class"), str) for item in items):
        raise ValueError("every instance must have a string class")
    fields = sorted(set().union(*(set(item) for item in items))) if items else []
    return {
        "json_member": members[0],
        "json_member_sha256": sha256_bytes(metadata_bytes),
        "location": metadata.get("rec_loc"),
        "setup": str(metadata.get("setup")) if metadata.get("setup") is not None else None,
        "instance_count": len(items),
        "class_counts": dict(sorted(Counter(item["class"] for item in items).items())),
        "contains_axis_named_field": any("axis" in field.lower() for field in fields),
        "fields": fields,
        "instances": [
            {
                "index": item.get("index"),
                "class": item["class"],
                "num_points_3d": item.get("num_points_3d"),
                "handle_support_points": item.get("handle_support_points"),
            }
            for item in items
        ],
        "ply_payload_opened": False,
    }


def fetch_bytes(url: str, timeout: int) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "tiny-omni-decision-r2-audit"})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        return response.read()


def audit_index_bytes(
    manifest_bytes: bytes,
    expected_manifest_sha256: str,
    output_dir: Path,
    timeout: int = 30,
) -> dict[str, Any]:
    manifest_hash = sha256_bytes(manifest_bytes)
    if manifest_hash.lower() != expected_manifest_sha256.lower():
        raise ValueError(f"manifest hash mismatch: {manifest_hash}")
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    output_dir.mkdir(parents=True)
    index = json.loads(manifest_bytes)
    if not isinstance(index, list):
        raise ValueError("official index must be a JSON array")
    selected = [
        row for row in index
        if isinstance(row, dict)
        and isinstance(row.get("path"), str)
        and PurePosixPath(row["path"]).name == "instance_annotations_3d.zip"
    ]
    if not selected:
        raise ValueError("official index contains no 3D instance annotations")
    sensor_audit = audit_manifest_bytes(manifest_bytes)
    sensor_locations = {
        group["location"] for group in sensor_audit["aligned_groups"]
    }
    records = []
    aggregate_classes: Counter[str] = Counter()
    aggregate_instances = 0
    for row in sorted(selected, key=lambda item: item["path"]):
        if not isinstance(row.get("id"), int) or not isinstance(row.get("size"), int):
            raise ValueError(f"invalid file ID or size for {row['path']}")
        payload = fetch_bytes(
            f"https://bonndata.uni-bonn.de/api/access/datafile/{row['id']}", timeout
        )
        if len(payload) != row["size"]:
            raise ValueError(f"size mismatch for {row['path']}: {len(payload)} != {row['size']}")
        summary = parse_instances_zip(payload)
        location = PurePosixPath(row["path"]).parts[0]
        if str(summary["location"]).strip("/") != location:
            raise ValueError(f"location mismatch for {row['path']}: {summary['location']}")
        archive_path = output_dir / f"{row['id']}-instance_annotations_3d.zip"
        archive_path.write_bytes(payload)
        summary.update(
            file_id=row["id"],
            source_path=row["path"],
            archive_bytes=len(payload),
            archive_sha256=sha256_bytes(payload),
            archive_local_name=archive_path.name,
            location_has_matched_video_force_tactile=location in sensor_locations,
        )
        aggregate_instances += summary["instance_count"]
        aggregate_classes.update(summary["class_counts"])
        records.append(summary)
    return {
        "status": "PASS_HOI_ALL_INSTANCE_METADATA_AUDIT_SCOPED",
        "manifest_sha256": manifest_hash,
        "manifest_entry_count": len(index),
        "annotation_archive_count": len(records),
        "annotation_archive_total_bytes": sum(item["archive_bytes"] for item in records),
        "annotation_location_count": len({item["location"] for item in records}),
        "matched_sensor_archive_count": sum(
            item["location_has_matched_video_force_tactile"] for item in records
        ),
        "aggregate_instance_count": aggregate_instances,
        "aggregate_class_counts_by_instance": dict(sorted(aggregate_classes.items())),
        "aligned_video_force_tactile_group_count": sensor_audit[
            "aligned_video_force_tactile_group_count"
        ],
        "aligned_video_force_tactile_location_count": sensor_audit[
            "aligned_video_force_tactile_location_count"
        ],
        "aligned_video_force_tactile_bytes": sensor_audit[
            "aligned_video_force_tactile_total_bytes"
        ],
        "archives": records,
        "recorded_media_downloaded": False,
        "sensor_streams_downloaded": False,
        "ply_payload_opened": False,
        "challenge_split_opened": False,
        "model_or_gpu_run": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--timeout", type=int, default=30)
    args = parser.parse_args()
    manifest = fetch_bytes(MANIFEST_URL, args.timeout)
    result = audit_index_bytes(
        manifest, args.expected_manifest_sha256, args.output_dir, timeout=args.timeout
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
