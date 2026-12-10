"""Check whether development rows can be read without touching audit chunks.

This metadata-only audit reads Zarr event IDs and chunk dimensions, never image
or label values. It is a gate before creating any feature cache.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def summarize_chunk_splits(
    source_ids: list[str], split_ids: dict[str, set[str]], row_chunk_size: int
) -> tuple[list[dict[str, Any]], int]:
    known_ids = set().union(*split_ids.values())
    if len(source_ids) != len(known_ids) * 12 or set(source_ids) != known_ids:
        raise ValueError("Membership IDs do not match the expected 12 rows per Zarr event")
    if row_chunk_size <= 0:
        raise ValueError("Invalid feature row chunk size")

    rows_per_event: Counter[str] = Counter(source_ids)
    chunk_split_rows: dict[int, Counter[str]] = defaultdict(Counter)
    for row_index, event_id in enumerate(source_ids):
        if rows_per_event[event_id] != 12:
            raise ValueError(f"Unexpected row count for event {event_id}")
        assigned = next((name for name, ids in split_ids.items() if event_id in ids), None)
        if assigned is None:
            raise ValueError(f"Unassigned event ID: {event_id}")
        chunk_split_rows[row_index // row_chunk_size][assigned] += 1

    chunk_count = (len(source_ids) + row_chunk_size - 1) // row_chunk_size
    records = []
    development_rows_in_audit_free_chunks = 0
    for chunk_index in range(chunk_count):
        counts = chunk_split_rows[chunk_index]
        has_audit = counts["sealed_audit"] > 0
        development_rows = counts["train"] + counts["validation"]
        if not has_audit:
            development_rows_in_audit_free_chunks += development_rows
        records.append(
            {
                "chunk_index": chunk_index,
                "rows": sum(counts.values()),
                "train_rows": counts["train"],
                "validation_rows": counts["validation"],
                "sealed_audit_rows": counts["sealed_audit"],
                "contains_sealed_audit": has_audit,
            }
        )
    return records, development_rows_in_audit_free_chunks


def audit_chunk_isolation(
    *, membership_dir: Path, zarr_path: Path, output_path: Path
) -> dict[str, Any]:
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing audit: {output_path}")
    try:
        import numpy as np
        import zarr
    except ImportError as error:  # pragma: no cover - local data runtime only
        raise RuntimeError("Install zarr 2.x and numpy in the data-audit environment") from error

    development = json.loads((membership_dir / "development-membership.json").read_text())
    sealed = json.loads((membership_dir / "sealed-audit-membership.json").read_text())
    split_ids = {
        "train": set(development["train_event_ids"]),
        "validation": set(development["validation_event_ids"]),
        "sealed_audit": set(sealed["sealed_audit_event_ids"]),
    }
    if split_ids["train"] & split_ids["validation"]:
        raise ValueError("Train and validation event IDs overlap")
    if (split_ids["train"] | split_ids["validation"]) & split_ids["sealed_audit"]:
        raise ValueError("Development and sealed-audit event IDs overlap")

    group = zarr.open_group(str(zarr_path), mode="r")
    source_ids = np.asarray(group["id"][:]).astype(str).tolist()
    row_chunk_size = int(group["features"].chunks[0])
    records, development_rows_in_audit_free_chunks = summarize_chunk_splits(
        source_ids, split_ids, row_chunk_size
    )
    chunk_count = len(records)

    audit_free = [item for item in records if not item["contains_sealed_audit"]]
    report = {
        "status": "METADATA_ONLY_CHUNK_ISOLATION_AUDIT",
        "features_or_labels_loaded": False,
        "sealed_audit_features_or_labels_loaded": False,
        "zarr_rows": len(source_ids),
        "rows_per_event": 12,
        "feature_row_chunk_size": row_chunk_size,
        "physical_row_chunks": chunk_count,
        "chunks_with_sealed_audit": chunk_count - len(audit_free),
        "chunks_without_sealed_audit": len(audit_free),
        "development_rows_in_chunks_without_sealed_audit": (
            development_rows_in_audit_free_chunks
        ),
        "development_rows_total": len(split_ids["train"] | split_ids["validation"]) * 12,
        "audit_free_chunk_details": audit_free,
        "interpretation": (
            "Only chunks without sealed-audit rows may be decoded if strict physical-chunk "
            "isolation is required. Rows in mixed chunks are ineligible for feature access."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--membership-dir", type=Path, required=True)
    parser.add_argument("--zarr", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            audit_chunk_isolation(
                membership_dir=args.membership_dir,
                zarr_path=args.zarr,
                output_path=args.output,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
