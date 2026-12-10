"""Validate sub-SEVIR publisher TRAIN labels without reading feature arrays."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


def compare_lightning_labels(binary_labels: Any, spatial_labels: Any) -> dict[str, Any]:
    import numpy as np

    targets = np.asarray(binary_labels).reshape(-1)
    masks = np.asarray(spatial_labels)
    if masks.ndim != 3 or len(targets) != len(masks):
        raise ValueError("Expected aligned [rows] binary targets and [rows,height,width] masks")
    binary_values = np.unique(targets)
    spatial_values = np.unique(masks)
    if not np.isin(binary_values, (0, 1)).all():
        raise ValueError(f"Expected binary label_1d_class, found {binary_values.tolist()}")
    if not np.isin(spatial_values, (0, 1)).all():
        raise ValueError(f"Expected binary label_2d_class, found {spatial_values.tolist()}")
    derived = (masks > 0).reshape(len(masks), -1).any(axis=1).astype(targets.dtype)
    mismatches = np.flatnonzero(derived != targets)
    histogram = Counter(targets.tolist())
    return {
        "rows": len(targets),
        "label_1d_class_counts": {str(k): int(v) for k, v in sorted(histogram.items())},
        "label_2d_class_values": spatial_values.tolist(),
        "positive_pixel_fraction": float((masks > 0).mean()),
        "derived_mask_target_mismatches": int(len(mismatches)),
        "first_mismatch_rows": mismatches[:20].astype(int).tolist(),
        "labels_are_exactly_consistent": bool(len(mismatches) == 0),
    }


def audit_train_targets(*, zarr_path: Path, output_path: Path) -> dict[str, Any]:
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing audit: {output_path}")
    try:
        import numpy as np
        import zarr
    except ImportError as error:  # pragma: no cover - local data runtime only
        raise RuntimeError("Install zarr 2.x and numpy in the data-audit environment") from error

    group = zarr.open_group(str(zarr_path), mode="r")
    ids = np.asarray(group["id"][:]).astype(str)
    timestamps = np.asarray(group["n_samples"][:], dtype=np.int64)
    targets = np.asarray(group["label_1d_class"][:])
    masks = np.asarray(group["label_2d_class"][:])
    if len(ids) != len(targets) or len(ids) != len(masks) or len(ids) != len(timestamps):
        raise ValueError("TRAIN coordinates and label arrays are not row-aligned")
    details = compare_lightning_labels(targets, masks)
    event_counts = Counter(ids.tolist())
    if set(event_counts.values()) != {12}:
        raise ValueError("Publisher TRAIN events must have exactly 12 rows")
    per_event_positive_frames = []
    for event_id in sorted(event_counts):
        indices = np.flatnonzero(ids == event_id)
        per_event_positive_frames.append(int(targets[indices].sum()))
    report = {
        "status": "PUBLISHER_TRAIN_LABEL_INTEGRITY_AUDIT",
        "partition": "publisher TRAIN only",
        "features_loaded": False,
        "validation_labels_loaded": False,
        "sealed_audit_used": False,
        "event_ids": len(event_counts),
        "per_event_positive_frame_count_histogram": {
            str(k): int(v) for k, v in sorted(Counter(per_event_positive_frames).items())
        },
        "label_comparison": details,
        "label_1d_raw_sha256": hashlib.sha256(np.ascontiguousarray(targets).tobytes()).hexdigest(),
        "label_2d_raw_sha256": hashlib.sha256(np.ascontiguousarray(masks).tobytes()).hexdigest(),
        "timestamps_sha256": hashlib.sha256(np.ascontiguousarray(timestamps).tobytes()).hexdigest(),
        "interpretation": (
            "This verifies internal consistency between publisher-provided frame labels and "
            "spatial masks; it does not establish meteorological correctness or task utility."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-zarr", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit_train_targets(zarr_path=args.train_zarr, output_path=args.output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
