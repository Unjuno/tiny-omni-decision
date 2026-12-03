"""Read-only, fail-closed group-coverage audit for a live BSD35k-CS prefix."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from typing import Any


def audit_prefix(
    run_dir: Path,
    *,
    verify_media_files: bool = False,
    previous_verified_rows: int | None = None,
    previous_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Summarize a consistent snapshot, optionally hashing its completed media files."""
    metadata_path = run_dir / "run-metadata.json"
    manifest_path = run_dir / "media-manifest.jsonl"
    before = metadata_path.read_bytes()
    metadata = json.loads(before)
    manifest_bytes = manifest_path.read_bytes()
    after = metadata_path.read_bytes()
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()

    if before != after:
        raise RuntimeError("run metadata changed while the snapshot was read; retry later")
    if metadata.get("media_manifest_sha256") != manifest_hash:
        raise RuntimeError("manifest hash does not match run metadata; retry later")

    line_bytes = manifest_bytes.splitlines(keepends=True)
    lines = [line.decode("utf-8").rstrip("\r\n") for line in line_bytes]
    if len(lines) != metadata.get("completed_examples"):
        raise RuntimeError("manifest row count does not match completed_examples")
    if metadata.get("processed_examples") != (
        metadata.get("completed_examples", 0) + metadata.get("excluded_examples", 0)
    ):
        raise RuntimeError("processed count does not equal completed plus excluded examples")

    rows = [json.loads(line) for line in lines]
    required = {"sound_id", "class", "uploader", "file_sha256"}
    if any(not required.issubset(row) for row in rows):
        raise RuntimeError("manifest row is missing an identity/group field")

    class_rows = Counter(row["class"] for row in rows)
    uploader_rows = Counter(row["uploader"] for row in rows)
    uploaders_by_class: dict[str, set[str]] = defaultdict(set)
    hashes_to_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        uploaders_by_class[row["class"]].add(row["uploader"])
        hashes_to_rows[row["file_sha256"]].append(row)

    support = [len(values) for values in uploaders_by_class.values()]
    duplicate_groups = [group for group in hashes_to_rows.values() if len(group) > 1]
    class_histograms = [len({row["class"] for row in group}) > 1 for group in duplicate_groups]
    uploader_histograms = [
        len({row["uploader"] for row in group}) > 1 for group in duplicate_groups
    ]
    top_ten_rows = sum(count for _, count in uploader_rows.most_common(10))
    if (previous_verified_rows is None) != (previous_manifest_sha256 is None):
        raise ValueError("previous row count and manifest hash must be supplied together")
    if previous_verified_rows is not None:
        if not verify_media_files:
            raise ValueError("incremental verification requires verify_media_files=True")
        if previous_verified_rows < 0 or previous_verified_rows > len(rows):
            raise ValueError("previous_verified_rows is outside the current manifest")
        previous_prefix = b"".join(line_bytes[:previous_verified_rows])
        if hashlib.sha256(previous_prefix).hexdigest() != previous_manifest_sha256:
            raise RuntimeError("previous verified manifest prefix hash does not match")

    rows_to_verify = rows[previous_verified_rows or 0 :]
    verified_files = 0
    verified_bytes = 0
    if verify_media_files:
        root = run_dir.resolve()
        for row in rows_to_verify:
            media_path = (root / str(row.get("relative_path", ""))).resolve()
            if not media_path.is_relative_to(root) or not media_path.is_file():
                raise RuntimeError(
                    f"media file is missing or outside the run directory: {row['sound_id']}"
                )
            file_hash = hashlib.sha256()
            file_bytes = 0
            with media_path.open("rb") as media_file:
                while chunk := media_file.read(1024 * 1024):
                    file_hash.update(chunk)
                    file_bytes += len(chunk)
            if file_bytes != row.get("file_bytes"):
                raise RuntimeError(f"media byte count mismatch for sound_id={row['sound_id']}")
            if file_hash.hexdigest() != row["file_sha256"]:
                raise RuntimeError(f"media SHA-256 mismatch for sound_id={row['sound_id']}")
            verified_files += 1
            verified_bytes += file_bytes

    return {
        "schema_version": 1,
        "status": (
            "IN_PROGRESS_PREFIX_MEDIA_HASH_VERIFIED_COVERAGE_ONLY"
            if verify_media_files
            else "IN_PROGRESS_PREFIX_METADATA_COVERAGE_ONLY"
        ),
        "snapshot_utc": datetime.now(UTC).isoformat(),
        "acquisition_attempt": run_dir.name,
        "processed_examples": metadata["processed_examples"],
        "completed_media_rows": len(rows),
        "duration_exclusions": metadata["excluded_examples"],
        "selected_examples": metadata["selected_examples"],
        "last_processed_sound_id": metadata.get("last_processed_sound_id"),
        "run_metadata_sha256": hashlib.sha256(before).hexdigest(),
        "media_manifest_sha256": manifest_hash,
        "stable_snapshot": True,
        "observed_class_count": len(class_rows),
        "class_rows_min_median_max": [
            min(class_rows.values()) if class_rows else 0,
            median(class_rows.values()) if class_rows else 0,
            max(class_rows.values()) if class_rows else 0,
        ],
        "unique_uploaders": len(uploader_rows),
        "largest_uploader_rows": max(uploader_rows.values(), default=0),
        "top_10_uploader_rows": top_ten_rows,
        "top_10_uploader_share": round(top_ten_rows / len(rows), 6) if rows else 0.0,
        "unique_uploaders_per_class_min_median_max": [
            min(support) if support else 0,
            median(support) if support else 0,
            max(support) if support else 0,
        ],
        "declared_duplicate_hash_groups": len(duplicate_groups),
        "declared_duplicate_excess_rows": sum(len(group) - 1 for group in duplicate_groups),
        "declared_cross_class_duplicate_groups": sum(class_histograms),
        "declared_cross_uploader_duplicate_groups": sum(uploader_histograms),
        "media_hash_verification": "PASS" if verify_media_files else "NOT_RUN",
        "media_files_verified": verified_files,
        "media_bytes_verified": verified_bytes,
        "previous_verified_media_rows": previous_verified_rows,
        "previous_manifest_sha256": previous_manifest_sha256,
        "new_rows_media_verified": verified_files,
        "audio_payload_opened": verify_media_files,
        "labels_human_verified": False,
        "fit_admission": False,
        "model_or_gpu_used": False,
        "sealed_evaluation_accessed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--verify-media-files", action="store_true")
    parser.add_argument("--previous-verified-rows", type=int)
    parser.add_argument("--previous-manifest-sha256")
    args = parser.parse_args()
    if (args.previous_verified_rows is None) != (args.previous_manifest_sha256 is None):
        parser.error(
            "--previous-verified-rows and --previous-manifest-sha256 must be used together"
        )
    if args.previous_verified_rows is not None and not args.verify_media_files:
        parser.error("incremental verification requires --verify-media-files")
    report = audit_prefix(
        args.run_dir,
        verify_media_files=args.verify_media_files,
        previous_verified_rows=args.previous_verified_rows,
        previous_manifest_sha256=args.previous_manifest_sha256,
    )
    serialized = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output_json:
        output = args.output_json.resolve()
        if output.is_relative_to(args.run_dir.resolve()):
            raise SystemExit("output must not be written inside the live acquisition directory")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(serialized, encoding="utf-8")
    print(serialized, end="")


if __name__ == "__main__":
    main()
