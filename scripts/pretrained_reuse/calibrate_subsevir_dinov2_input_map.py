"""Calibrate fixed DINOv2 RGB views from a deterministic TRAIN-only sample."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def rgb_views(
    features: Any,
    channel_indices: dict[str, int],
    lower: dict[str, float],
    upper: dict[str, float],
) -> dict[str, Any]:
    import numpy as np

    values = np.asarray(features)
    if values.ndim != 4 or values.shape[-1] != len(channel_indices):
        raise ValueError("Expected [N,H,W,C] input with the named channels")

    def scale(name: str) -> Any:
        denominator = upper[name] - lower[name]
        if denominator <= 0:
            raise ValueError(f"Invalid calibration range for {name}")
        result = np.clip((values[..., channel_indices[name]] - lower[name]) / denominator, 0, 1)
        return result

    vis = scale("vis")
    ir069 = scale("ir069")
    ir107 = scale("ir107")
    vil = scale("vil")
    return {
        "satellite_only": np.stack([vis, ir069, ir107], axis=-1),
        "radar_only": np.stack([vil, vil, vil], axis=-1),
        "combined": np.stack([vil, vis, (ir069 + ir107) / 2], axis=-1),
    }


def calibrate_train_map(
    *, train_zarr: Path, output_path: Path, event_count: int = 512
) -> dict[str, Any]:
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite input-map calibration: {output_path}")
    try:
        import numpy as np
        import zarr
    except ImportError as error:  # pragma: no cover - local data runtime only
        raise RuntimeError("Install zarr 2.x and numpy in the data-audit environment") from error

    group = zarr.open_group(str(train_zarr), mode="r")
    ids = np.asarray(group["id"][:]).astype(str).tolist()
    unique_ids = sorted(set(ids))
    if len(unique_ids) != 5_000 or len(ids) != 60_000:
        raise ValueError("Unexpected publisher TRAIN coverage")
    if not 1 <= event_count <= len(unique_ids):
        raise ValueError("Calibration event count is outside the TRAIN corpus")
    channel_names = np.asarray(group["n_channel"][:]).astype(str).tolist()
    expected = ["ir069", "ir107", "vil", "vis"]
    if set(channel_names) != set(expected):
        raise ValueError(f"Unexpected source channels: {channel_names}")
    channel_indices = {name: channel_names.index(name) for name in expected}
    selected_ids = sorted(
        unique_ids,
        key=lambda event_id: hashlib.sha256(f"17\0{event_id}".encode()).hexdigest(),
    )[:event_count]
    id_to_rows: dict[str, list[int]] = {event_id: [] for event_id in selected_ids}
    for row_index, event_id in enumerate(ids):
        if event_id in id_to_rows:
            id_to_rows[event_id].append(row_index)
    if any(len(rows) != 12 for rows in id_to_rows.values()):
        raise ValueError("Selected TRAIN events must have 12 frame rows")
    row_indices = []
    for event_id in selected_ids:
        selector = int(hashlib.sha256(f"17\0frame\0{event_id}".encode()).hexdigest()[:8], 16)
        row_indices.append(id_to_rows[event_id][selector % 12])
    sample = np.asarray(group["features"].oindex[row_indices, :, :, :], dtype=np.float32)
    lower: dict[str, float] = {}
    upper: dict[str, float] = {}
    stats = []
    for name, index in channel_indices.items():
        values = sample[..., index].reshape(-1)
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite values in sampled training channel: {name}")
        lower[name] = float(np.quantile(values, 0.005))
        upper[name] = float(np.quantile(values, 0.995))
        stats.append(
            {
                "channel": name,
                "mean": float(values.mean()),
                "std": float(values.std()),
                "min": float(values.min()),
                "max": float(values.max()),
                "p0_5": lower[name],
                "p99_5": upper[name],
                "finite_fraction": 1.0,
            }
        )
    result = rgb_views(sample[:1], channel_indices, lower, upper)
    report: dict[str, Any] = {
        "status": "TRAIN_ONLY_FIXED_RGB_MAP_CALIBRATION",
        "seed": 17,
        "sampled_event_count": event_count,
        "sampled_frame_count": len(row_indices),
        "sampled_event_ids_sha256": hashlib.sha256(
            "\n".join(selected_ids).encode("utf-8")
        ).hexdigest(),
        "source_channel_order": channel_names,
        "source_channel_stats": stats,
        "mapping": {
            "clip_quantiles": [0.005, 0.995],
            "scale_to": [0.0, 1.0],
            "satellite_only_rgb": ["vis", "ir069", "ir107"],
            "radar_only_rgb": ["vil", "vil", "vil"],
            "combined_rgb": ["vil", "vis", "mean(ir069,ir107)"],
            "dino_processor": (
                "pinned local AutoImageProcessor, bicubic shortest edge 256, center crop 224, "
                "ImageNet mean/std"
            ),
            "lower_by_channel": lower,
            "upper_by_channel": upper,
        },
        "smoke_view_shape": {key: list(value.shape) for key, value in result.items()},
        "validation_or_audit_values_read": False,
        "labels_read": False,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-zarr", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--event-count", type=int, default=512)
    args = parser.parse_args()
    report = calibrate_train_map(
        train_zarr=args.train_zarr, output_path=args.output, event_count=args.event_count
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
