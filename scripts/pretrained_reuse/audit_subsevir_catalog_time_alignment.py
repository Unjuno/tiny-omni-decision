"""Audit sub-SEVIR CF sample times against original SEVIR catalog windows.

Only the Zarr ``id`` and ``n_samples`` coordinates plus the supplied catalog
are read. Feature and label arrays are never opened by this audit.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

_CF_MINUTES_RE = re.compile(r"^minutes since (.+)$")
_UPSTREAM_READER_REVISION = "eb061805d61daba07572da4753a165b0ad64d5c3"


def parse_cf_minutes_origin(units: str) -> datetime:
    match = _CF_MINUTES_RE.fullmatch(units.strip())
    if match is None:
        raise ValueError(f"Unsupported n_samples CF units: {units!r}")
    return datetime.fromisoformat(match.group(1).replace("Z", "+00:00"))


def closest_catalog_offset_error_minutes(
    sample_time: datetime, event_center: datetime, minute_offsets: list[int]
) -> float:
    if not minute_offsets:
        raise ValueError("Catalog event has no minute offsets")
    return min(
        abs((sample_time - (event_center + timedelta(minutes=offset))).total_seconds())
        / 60.0
        for offset in minute_offsets
    )


def audit_time_alignment(
    *,
    event_ids: list[str],
    sample_minutes: list[int],
    units: str,
    catalog_rows: dict[str, dict[str, str]],
    coordinate_sha256: str,
    tolerance_seconds: float = 60.0,
) -> dict[str, Any]:
    if len(event_ids) != len(sample_minutes) or not event_ids:
        raise ValueError("Expected non-empty aligned event IDs and sample coordinates")
    origin = parse_cf_minutes_origin(units)
    rows_by_id: dict[str, list[int]] = defaultdict(list)
    missing_catalog_ids: set[str] = set()
    for index, event_id in enumerate(event_ids):
        rows_by_id[event_id].append(index)
        if event_id not in catalog_rows:
            missing_catalog_ids.add(event_id)
    if missing_catalog_ids:
        raise ValueError(f"Catalog is missing event IDs: {sorted(missing_catalog_ids)[:10]}")

    matches = 0
    canonical_reader_matches = 0
    row_errors: list[float] = []
    all_event_rows_match = 0
    all_event_rows_canonical_match = 0
    event_spacing_5min = 0
    event_monotonic = 0
    events_with_at_least_two_rows = 0
    event_duplicate_times = 0
    examples: list[dict[str, Any]] = []
    for event_id, indices in rows_by_id.items():
        row = catalog_rows[event_id]
        center = datetime.fromisoformat(row["time_utc"].replace("Z", "+00:00"))
        offsets = [int(value) for value in row["minute_offsets"].split(":")]
        times = [origin + timedelta(minutes=sample_minutes[index]) for index in indices]
        errors = [closest_catalog_offset_error_minutes(time, center, offsets) for time in times]
        row_errors.extend(errors)
        row_matches = [error * 60 <= tolerance_seconds for error in errors]
        matches += sum(row_matches)
        canonical_offsets = list(range(-120, 121, 5))
        canonical_matches = [
            closest_catalog_offset_error_minutes(time, center, canonical_offsets) * 60
            <= tolerance_seconds
            for time in times
        ]
        canonical_reader_matches += sum(canonical_matches)
        all_event_rows_canonical_match += all(canonical_matches)
        all_event_rows_match += all(row_matches)
        deltas = [
            (times[i] - center).total_seconds() / 60.0 for i in range(len(times))
        ]
        steps = [
            (times[i + 1] - times[i]).total_seconds() / 60.0
            for i in range(len(times) - 1)
        ]
        if steps:
            events_with_at_least_two_rows += 1
            event_monotonic += all(step > 0 for step in steps)
            event_spacing_5min += all(step == 5 for step in steps)
        event_duplicate_times += len(set(times)) != len(times)
        if len(examples) < 20 and not all(row_matches):
            examples.append(
                {
                    "event_id": event_id,
                    "catalog_center": center.isoformat(),
                    "row_count": len(indices),
                    "first_sample_time": times[0].isoformat(),
                    "last_sample_time": times[-1].isoformat(),
                    "first_center_delta_minutes": deltas[0],
                    "last_center_delta_minutes": deltas[-1],
                    "rows_within_catalog_offsets": sum(row_matches),
                    "max_nearest_offset_error_minutes": max(errors),
                }
            )

    return {
        "status": "SUBSEVIR_CF_COORDINATE_TO_CATALOG_TIME_AUDIT",
        "features_loaded": False,
        "labels_loaded": False,
        "sealed_audit_used": False,
        "row_count": len(event_ids),
        "event_count": len(rows_by_id),
        "n_samples_units": units,
        "upstream_reader_revision": _UPSTREAM_READER_REVISION,
        "upstream_reader_reference": (
            "https://github.com/MIT-AI-Accelerator/eie-sevir/blob/"
            f"{_UPSTREAM_READER_REVISION}/sevir/generator.py"
        ),
        "catalog_match_tolerance_seconds": tolerance_seconds,
        "rows_with_cf_time_inside_catalog_minute_offsets": matches,
        "row_match_fraction": matches / len(event_ids),
        "rows_with_cf_time_inside_upstream_reader_frame_offsets": canonical_reader_matches,
        "upstream_reader_frame_offset_rule": (
            "-120 to +120 minutes inclusive in 5-minute increments"
        ),
        "events_with_all_rows_inside_upstream_reader_frame_offsets": all_event_rows_canonical_match,
        "events_with_all_rows_inside_catalog_offsets": all_event_rows_match,
        "events_with_all_rows_inside_catalog_offsets_fraction": (
            all_event_rows_match / len(rows_by_id)
        ),
        "events_with_at_least_two_rows": events_with_at_least_two_rows,
        "events_with_strict_5_minute_monotonic_coordinates": event_spacing_5min,
        "events_with_strictly_monotonic_coordinates": event_monotonic,
        "events_with_duplicate_cf_times": event_duplicate_times,
        "nearest_offset_error_minutes": {
            "min": min(row_errors),
            "median": sorted(row_errors)[len(row_errors) // 2],
            "max": max(row_errors),
        },
        "event_id_coordinate_sha256": hashlib.sha256(
            "\n".join(event_ids).encode("utf-8")
        ).hexdigest(),
        "n_samples_int64_sha256": coordinate_sha256,
        "example_events_with_catalog_time_mismatch": examples,
        "interpretation": (
            "A CF time coordinate outside the catalog event's available offsets is a "
            "provenance mismatch. It does not alone establish that feature and label "
            "arrays are misaligned within a row; it does block use of these absolute "
            "timestamps for temporal claims until the publisher transform is explained."
        ),
    }


def sha256_array(values: Any) -> str:
    import numpy as np

    return hashlib.sha256(np.ascontiguousarray(values, dtype=np.int64).tobytes()).hexdigest()


def load_catalog(path: Path, event_ids: set[str]) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row.get("img_type") == "vil" and row.get("id") in event_ids:
                result[row["id"]] = row
    return result


def audit_zarr(*, zarr_path: Path, catalog_path: Path) -> dict[str, Any]:
    import numpy as np
    import zarr

    group = zarr.open_group(str(zarr_path), mode="r")
    ids_array = np.asarray(group["id"][:]).astype(str)
    samples_array = np.asarray(group["n_samples"][:], dtype=np.int64)
    if ids_array.ndim != 1 or samples_array.ndim != 1:
        raise ValueError("Expected 1-D id and n_samples coordinates")
    catalog_rows = load_catalog(catalog_path, set(ids_array.tolist()))
    return audit_time_alignment(
        event_ids=ids_array.tolist(),
        sample_minutes=samples_array.tolist(),
        units=str(group["n_samples"].attrs["units"]),
        catalog_rows=catalog_rows,
        coordinate_sha256=sha256_array(samples_array),
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zarr", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--partition", choices=("train", "validation"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing receipt: {args.output}")
    report = audit_zarr(zarr_path=args.zarr, catalog_path=args.catalog)
    report["partition"] = args.partition
    report["zarr_path"] = str(args.zarr)
    report["catalog_sha256"] = sha256_file(args.catalog)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
