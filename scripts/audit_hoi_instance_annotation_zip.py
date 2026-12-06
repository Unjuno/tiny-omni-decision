"""Read-only schema audit for a pinned Hoi! 3D instance-annotation archive."""

import argparse
import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path


def summarize_archive(payload: bytes) -> dict:
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = [name for name in archive.namelist() if name.endswith("/instances.json")]
        if len(names) != 1:
            raise ValueError(f"expected exactly one instances.json, found {len(names)}")
        member = archive.read(names[0])
    data = json.loads(member)
    items = data.get("items")
    if not isinstance(items, list) or not items or data.get("num_instances") != len(items):
        raise ValueError("instances.json has invalid item/count structure")
    field_sets = [set(item) for item in items]
    common_fields = sorted(set.intersection(*field_sets))
    all_fields = sorted(set.union(*field_sets))
    motion_fields = [
        field for field in all_fields
        if any(
            token in field.lower()
            for token in ("axis", "joint", "angle", "displacement", "state")
        )
    ]
    return {
        "json_member": names[0],
        "json_member_sha256": hashlib.sha256(member).hexdigest(),
        "recording_location": data.get("rec_loc"),
        "setup": data.get("setup"),
        "instance_count": len(items),
        "class_counts": dict(
            sorted(Counter(item.get("class", "UNKNOWN") for item in items).items())
        ),
        "common_fields": common_fields,
        "fields_with_axis_or_motion_terms": motion_fields,
        "has_numeric_axis_ground_truth": any("axis" in item for item in items),
        "instances": [
            {
                "index": item.get("index"),
                "class": item.get("class"),
                "num_points_3d": item.get("num_points_3d"),
                "handle_support_points": item.get("handle_support_points"),
            }
            for item in items
        ],
    }


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    actual_hash = sha256(args.zip)
    if actual_hash.lower() != args.expected_sha256.lower():
        raise SystemExit(f"input hash mismatch: expected {args.expected_sha256}, got {actual_hash}")
    summary = summarize_archive(args.zip.read_bytes())
    result = {
        "status": "PASS_HOI_INSTANCE_SCHEMA_AUDIT_SCOPED",
        "archive_sha256": actual_hash,
        "archive_bytes": args.zip.stat().st_size,
        **summary,
        "ply_point_clouds_opened": False,
        "recorded_media_opened": False,
        "checkpoint_loaded": False,
        "model_or_gpu_run": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
