"""Audit labels from the publisher validation partition only, without features."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from scripts.pretrained_reuse.audit_subsevir_train_target_integrity import (
    compare_lightning_labels,
)


def audit_validation_labels(*, zarr_path: Path, output_path: Path) -> dict[str, Any]:
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing validation audit: {output_path}")
    try:
        import numpy as np
        import zarr
    except ImportError as error:  # pragma: no cover - local data runtime only
        raise RuntimeError("Install zarr 2.x and numpy in the data-audit environment") from error

    group = zarr.open_group(str(zarr_path), mode="r")
    if "features" in group:
        raise ValueError("Validation feature array must not be present in this labels-only view")
    ids = np.asarray(group["id"][:]).astype(str)
    timestamps = np.asarray(group["n_samples"][:], dtype=np.int64)
    binary = np.asarray(group["label_1d_class"][:])
    spatial = np.asarray(group["label_2d_class"][:])
    if len(ids) != len(timestamps):
        raise ValueError("Validation ID and timestamp coordinate lengths differ")
    result = compare_lightning_labels(binary, spatial)
    counts = Counter(ids.tolist())
    incomplete_ids = sorted(event_id for event_id, count in counts.items() if count != 12)
    report: dict[str, Any] = {
        "status": "PUBLISHER_VALIDATION_LABEL_INTEGRITY_ONLY",
        "partition": "publisher validation",
        "features_loaded": False,
        "model_predictions_loaded": False,
        "model_evaluation_or_selection_performed": False,
        "sealed_audit_used": False,
        "event_ids": len(counts),
        "frame_rows": len(ids),
        "incomplete_event_ids": incomplete_ids,
        "events_with_duplicate_timestamps": sum(
            len(set(timestamps[np.asarray(ids == event_id)].tolist())) != count
            for event_id, count in counts.items()
        ),
        "label_comparison": result,
        "label_1d_raw_sha256": hashlib.sha256(
            np.ascontiguousarray(binary).tobytes()
        ).hexdigest(),
        "label_2d_raw_sha256": hashlib.sha256(
            np.ascontiguousarray(spatial).tobytes()
        ).hexdigest(),
        "interpretation": (
            "This checks label encoding consistency in the development validation partition. "
            "It is not a model quality evaluation and validation is no longer blind."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-zarr", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit_validation_labels(zarr_path=args.validation_zarr, output_path=args.output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
