"""Recheck DROID's scene-label coverage without persisting metadata identities."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

GCS_OBJECT_URL = "https://storage.googleapis.com/storage/v1/b/gresearch/o/"
MAX_METADATA_BYTES = 256_000


def summarize_scene_ids(
    scene_ids: list[int], *, raw_key_matches: int, expected_records: int
) -> dict[str, int | float]:
    """Remove the known -1 table sentinel from the earlier raw membership count."""
    if len(scene_ids) != expected_records:
        raise ValueError("scene ID count does not match the pinned sample")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in scene_ids):
        raise ValueError("scene IDs must be integers")

    invalid_sentinel_count = sum(value == -1 for value in scene_ids)
    valid_join_count = raw_key_matches - invalid_sentinel_count
    valid_record_count = expected_records - invalid_sentinel_count
    if not 0 <= valid_join_count <= valid_record_count:
        raise ValueError("sentinel-corrected join count is inconsistent")

    return {
        "sample_records": expected_records,
        "invalid_scene_id_minus_one_rows": invalid_sentinel_count,
        "valid_scene_id_rows": valid_record_count,
        "valid_scene_label_join_rows": valid_join_count,
        "valid_scene_label_join_rate": valid_join_count / valid_record_count
        if valid_record_count
        else 0.0,
        "unique_scene_ids_including_sentinel": len(set(scene_ids)),
        "unique_valid_scene_ids": len({value for value in scene_ids if value >= 0}),
    }


def fetch_pinned_metadata(record: dict[str, Any]) -> int:
    """Fetch one pinned metadata JSON, verify both hashes, and return its scene ID."""
    object_name = record["object"]
    generation = record["generation"]
    url = (
        GCS_OBJECT_URL
        + urllib.parse.quote(object_name, safe="")
        + "?alt=media&generation="
        + urllib.parse.quote(str(generation), safe="")
    )
    request = urllib.request.Request(url, headers={"User-Agent": "tiny-omni-decision-audit/1"})
    with urllib.request.urlopen(request, timeout=45) as response:
        payload = response.read(MAX_METADATA_BYTES + 1)
    if len(payload) > MAX_METADATA_BYTES:
        raise ValueError("metadata object exceeds the bounded payload size")
    if len(payload) != record["actual_bytes"]:
        raise ValueError("metadata byte length changed")
    if base64.b64encode(hashlib.md5(payload).digest()).decode("ascii") != record[
        "actual_md5_base64"
    ]:
        raise ValueError("GCS MD5 mismatch")
    if hashlib.sha256(payload).hexdigest() != record["metadata_sha256"]:
        raise ValueError("metadata SHA-256 mismatch")

    metadata = json.loads(payload)
    scene_id = metadata.get("scene_id")
    if isinstance(scene_id, bool) or not isinstance(scene_id, int):
        raise ValueError("metadata scene_id is missing or not an integer")
    return scene_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--raw-key-matches", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error("--workers must be between 1 and 8")

    records = [json.loads(line) for line in args.records.read_text(encoding="utf-8").splitlines()]
    if not records:
        parser.error("the pinned metadata sample is empty")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        scene_ids = list(pool.map(fetch_pinned_metadata, records))
    summary = summarize_scene_ids(
        scene_ids, raw_key_matches=args.raw_key_matches, expected_records=len(records)
    )
    receipt = {
        "schema_version": 1,
        "status": "PASS_PINNED_METADATA_RECHECK",
        "source": "gs://gresearch/robotics/droid_raw/1.0.1/",
        "sample_records_sha256": hashlib.sha256(args.records.read_bytes()).hexdigest(),
        "sample_records": len(records),
        "payload_hashes_verified": len(records),
        "prior_raw_key_matches_including_sentinel": args.raw_key_matches,
        "corrected_join": summary,
        "raw_scene_ids_or_identity_values_persisted": False,
        "media_or_trajectory_read": False,
        "validation_test_or_sealed_audit_accessed": False,
        "model_or_gpu_used": False,
        "created_utc": datetime.now(UTC).isoformat(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
