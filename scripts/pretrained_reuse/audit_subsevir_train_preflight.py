"""Run a fixed CPU-only data-quality smoke on TRAIN rows from sub-SEVIR."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def binary_target_from_spatial_class(labels: Any) -> Any:
    """Derive image-level lightning presence from the pixelwise class mask."""
    import numpy as np

    values = np.asarray(labels)
    if values.ndim != 3:
        raise ValueError("spatial class labels must have shape [examples, height, width]")
    if not np.isin(np.unique(values), (0, 1)).all():
        raise ValueError("spatial class labels must be binary")
    return (values > 0).reshape(len(values), -1).any(axis=1).astype(np.int8)


def sha256_ids(values: list[str]) -> str:
    return hashlib.sha256("\n".join(values).encode("utf-8")).hexdigest()


def audit_train_preflight(
    *,
    membership_path: Path,
    zarr_path: Path,
    output_path: Path,
    seed: int = 17,
    event_count: int = 16,
) -> dict[str, Any]:
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing smoke output: {output_path}")
    try:
        import numpy as np
        import zarr
    except ImportError as error:  # pragma: no cover - exercised in the local data runtime
        raise RuntimeError(
            "Install zarr 2.x and numcodecs in the data-audit environment"
        ) from error

    membership = json.loads(membership_path.read_text(encoding="utf-8"))
    train_ids = set(membership["train_event_ids"])
    if not train_ids:
        raise ValueError("TRAIN membership is empty")
    group = zarr.open_group(str(zarr_path), mode="r")
    source_ids = np.asarray(group["id"][:]).astype(str).tolist()
    row_indices: dict[str, list[int]] = defaultdict(list)
    for index, event_id in enumerate(source_ids):
        if event_id in train_ids:
            row_indices[event_id].append(index)
    if set(row_indices) != train_ids:
        raise ValueError("TRAIN membership and Zarr event IDs differ")
    if any(len(indices) != 12 for indices in row_indices.values()):
        raise ValueError("TRAIN event IDs must each contain exactly 12 frames")

    row_chunk_size = int(group["features"].chunks[0])
    chunk_to_ids: dict[int, list[str]] = defaultdict(list)
    for event_id, indices in row_indices.items():
        chunks = {index // row_chunk_size for index in indices}
        if len(chunks) != 1:
            raise ValueError(f"Event {event_id} crosses a storage chunk boundary")
        chunk_to_ids[next(iter(chunks))].append(event_id)
    eligible_chunks = sorted(
        chunk for chunk, values in chunk_to_ids.items() if len(values) >= event_count
    )
    if not eligible_chunks:
        raise ValueError(f"No storage chunk contains {event_count} TRAIN events")
    chunk = eligible_chunks[0]
    selected_ids = sorted(
        chunk_to_ids[chunk],
        key=lambda event_id: hashlib.sha256(f"{seed}\0{event_id}".encode()).hexdigest(),
    )[:event_count]
    indices = np.asarray(
        [index for event_id in selected_ids for index in row_indices[event_id]], dtype=np.int64
    )

    # The source Zarr uses shared 7,500-row chunks across its internal splits.
    # Only TRAIN row indices are returned and inspected; split-specific caches
    # are required before routine model iteration to avoid decoding mixed rows.
    features = np.asarray(group["features"].oindex[indices.tolist(), :, :, :])
    spatial_labels = np.asarray(group["label_2d_class"].oindex[indices.tolist(), :, :])
    targets = binary_target_from_spatial_class(spatial_labels)
    if features.shape != (event_count * 12, 48, 48, 4):
        raise ValueError(f"Unexpected feature shape: {features.shape}")
    if spatial_labels.shape != (event_count * 12, 48, 48):
        raise ValueError(f"Unexpected spatial-label shape: {spatial_labels.shape}")

    channel_names = np.asarray(group["n_channel"][:]).astype(str).tolist()
    channel_metrics = []
    for channel_index, name in enumerate(channel_names):
        values = features[..., channel_index]
        channel_metrics.append(
            {
                "channel": name,
                "finite_fraction": float(np.isfinite(values).mean()),
                "mean": float(np.nanmean(values)),
                "std": float(np.nanstd(values)),
                "min": float(np.nanmin(values)),
                "max": float(np.nanmax(values)),
            }
        )
    report = {
        "status": "TRAIN_ONLY_DATA_QUALITY_SMOKE",
        "seed": seed,
        "storage_chunk_index": chunk,
        "storage_chunk_rows": row_chunk_size,
        "selected_event_ids": selected_ids,
        "selected_event_ids_sha256": sha256_ids(selected_ids),
        "selected_examples": int(len(indices)),
        "feature_shape": list(features.shape),
        "spatial_label_shape": list(spatial_labels.shape),
        "feature_finite_fraction": float(np.isfinite(features).mean()),
        "channels": channel_metrics,
        "spatial_class_values": np.unique(spatial_labels).tolist(),
        "derived_binary_target_counts": {
            "lightning_present": int(targets.sum()),
            "no_lightning": int(len(targets) - targets.sum()),
        },
        "positive_pixel_fraction": float((spatial_labels > 0).mean()),
        "label_1d_class_loaded": False,
        "validation_rows_returned_or_inspected": False,
        "sealed_audit_rows_returned_or_inspected": False,
        "storage_note": (
            "The source reader may decompress shared Zarr chunks containing other splits. "
            "Only the selected TRAIN rows are returned to this audit; create split-specific "
            "caches before routine model iteration."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--membership", type=Path, required=True)
    parser.add_argument("--zarr", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--event-count", type=int, default=16)
    args = parser.parse_args()
    print(
        json.dumps(
            audit_train_preflight(
                membership_path=args.membership,
                zarr_path=args.zarr,
                output_path=args.output,
                seed=args.seed,
                event_count=args.event_count,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
