"""Extract frozen DINOv2-S CLS features for sub-SEVIR publisher partitions."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from scripts.pretrained_reuse.audit_dinov2_small_checkpoint import (
    MODEL_ID,
    PARAMETERS,
    REVISION,
    WEIGHTS_SHA256,
    sha256_file,
)
from scripts.pretrained_reuse.calibrate_subsevir_dinov2_input_map import rgb_views


def extract_features(
    *,
    zarr_path: Path,
    input_map_path: Path,
    model_dir: Path,
    output_dir: Path,
    partition: str,
    device_name: str,
    batch_size: int,
    zarr_site_packages: Path | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite feature extraction: {output_dir}")
    if partition not in {"train", "validation"}:
        raise ValueError("Only publisher train or development validation may be extracted")
    if device_name not in {"cpu", "cuda"}:
        raise ValueError("device must be cpu or cuda")
    if batch_size <= 0 or (limit is not None and limit <= 0):
        raise ValueError("batch_size and limit must be positive")
    try:
        import torch
        from transformers import AutoImageProcessor, AutoModel
    except ImportError as error:  # pragma: no cover - local model runtime only
        raise RuntimeError(
            "Install torch, zarr and transformers in the extraction runtime"
        ) from error
    if zarr_site_packages is not None:
        if not zarr_site_packages.is_dir():
            raise FileNotFoundError(f"zarr site-packages path does not exist: {zarr_site_packages}")
        sys.path.append(str(zarr_site_packages))
    try:
        import zarr
    except ImportError as error:  # pragma: no cover - local data runtime only
        raise RuntimeError(
            "Add the existing zarr 2.x environment with --zarr-site-packages"
        ) from error

    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    model_weights = model_dir / "model.safetensors"
    if sha256_file(model_weights) != WEIGHTS_SHA256:
        raise ValueError("DINOv2-S checkpoint hash does not match the pinned weight")
    input_map = json.loads(input_map_path.read_text(encoding="utf-8"))
    mapping = input_map["mapping"]
    lower = mapping["lower_by_channel"]
    upper = mapping["upper_by_channel"]

    group = zarr.open_group(str(zarr_path), mode="r")
    source = group["features"]
    channel_names = np.asarray(group["n_channel"][:]).astype(str).tolist()
    channel_indices = {name: channel_names.index(name) for name in ("ir069", "ir107", "vil", "vis")}
    if len(channel_names) != 4:
        raise ValueError(f"Unexpected channel inventory: {channel_names}")
    ids = np.asarray(group["id"][:]).astype(str)
    timestamps = np.asarray(group["n_samples"][:], dtype=np.int64)
    labels = np.asarray(group["label_1d_class"][:]).reshape(-1)
    if not (len(ids) == len(timestamps) == len(labels) == source.shape[0]):
        raise ValueError("Features, labels and coordinates are not row-aligned")
    if not np.isin(np.unique(labels), (0, 1)).all():
        raise ValueError("Publisher binary labels contain unsupported values")
    row_count = len(ids) if limit is None else min(limit, len(ids))

    model = AutoModel.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False, use_safetensors=True
    ).to(device).eval()
    if sum(parameter.numel() for parameter in model.parameters()) != PARAMETERS:
        raise ValueError("Unexpected DINOv2-S parameter count")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    processor = AutoImageProcessor.from_pretrained(model_dir, local_files_only=True)

    output_dir.mkdir(parents=True)
    feature_arrays = {
        view: np.lib.format.open_memmap(
            output_dir / f"{view}-cls.npy", mode="w+", dtype=np.float32, shape=(row_count, 384)
        )
        for view in ("satellite_only", "radar_only", "combined")
    }
    started = time.perf_counter()
    nonfinite_features = Counter()
    source_nonfinite = 0
    row_chunk = max(1, int(source.chunks[0]))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        for start in range(0, row_count, row_chunk):
            end = min(start + row_chunk, row_count)
            block = np.asarray(source[start:end, :, :, :], dtype=np.float32)
            source_nonfinite += int(block.size - np.isfinite(block).sum())
            views = rgb_views(block, channel_indices, lower, upper)
            for view_name, view_pixels in views.items():
                for batch_start in range(0, end - start, batch_size):
                    batch_end = min(batch_start + batch_size, end - start)
                    pixels = np.rint(view_pixels[batch_start:batch_end] * 255.0).astype(np.uint8)
                    inputs = processor(images=list(pixels), return_tensors="pt")
                    inputs = {key: value.to(device) for key, value in inputs.items()}
                    output = model(**inputs).last_hidden_state[:, 0, :]
                    values = output.float().cpu().numpy()
                    nonfinite_features[view_name] += int(values.size - np.isfinite(values).sum())
                    absolute_start = start + batch_start
                    absolute_end = start + batch_end
                    feature_arrays[view_name][absolute_start:absolute_end] = values
            del views, block
    for array in feature_arrays.values():
        array.flush()

    if source_nonfinite:
        raise ValueError(f"Found {source_nonfinite} non-finite source feature values")
    if any(nonfinite_features.values()):
        raise ValueError(f"Non-finite DINOv2 feature values: {dict(nonfinite_features)}")
    for view_name in list(feature_arrays):
        del feature_arrays[view_name]

    def digest_array(values: np.ndarray) -> str:
        return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()

    np.save(output_dir / "labels.npy", labels[:row_count].astype(np.int8))
    np.save(output_dir / "event_ids.npy", ids[:row_count])
    np.save(output_dir / "timestamps.npy", timestamps[:row_count])
    elapsed = time.perf_counter() - started
    report = {
        "status": (
            "PASS_FROZEN_FEATURES_EXTRACTED"
            if limit is None
            else "SMOKE_FROZEN_FEATURES_EXTRACTED"
        ),
        "partition": partition,
        "rows": row_count,
        "events": len(set(ids[:row_count].tolist())),
        "source_channel_order": channel_names,
        "task": "same-time binary lightning frame decision",
        "labels_sha256": digest_array(labels[:row_count]),
        "ordered_event_ids_sha256": hashlib.sha256(
            "\n".join(ids[:row_count].tolist()).encode()
        ).hexdigest(),
        "timestamps_sha256": digest_array(timestamps[:row_count]),
        "feature_hashes": {
            view: sha256_file(output_dir / f"{view}-cls.npy")
            for view in ("satellite_only", "radar_only", "combined")
        },
        "feature_shape": [row_count, 384],
        "views": ["satellite_only", "radar_only", "combined"],
        "encoder": {
            "model": MODEL_ID,
            "revision": REVISION,
            "weights_sha256": WEIGHTS_SHA256,
            "parameters": PARAMETERS,
            "frozen": True,
        },
        "input_map_sha256": sha256_file(input_map_path),
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "numpy": np.__version__,
            "zarr": zarr.__version__,
            "zarr_site_packages": str(zarr_site_packages) if zarr_site_packages else None,
            "device": str(device),
            "dtype": str(next(model.parameters()).dtype),
            "batch_size": batch_size,
            "wall_seconds": elapsed,
            "rows_per_second_all_views": row_count * 3 / elapsed,
            "peak_cuda_allocated_bytes": (
                int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
            ),
        },
        "training_or_gradients": False,
        "validation_features_used_for_selection": False,
        "sealed_audit_used": False,
    }
    (output_dir / "run-metadata.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zarr", type=Path, required=True)
    parser.add_argument("--input-map", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--partition", choices=["train", "validation"], required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--zarr-site-packages", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    result = extract_features(
        zarr_path=args.zarr,
        input_map_path=args.input_map,
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        partition=args.partition,
        device_name=args.device,
        batch_size=args.batch_size,
        zarr_site_packages=args.zarr_site_packages,
        limit=args.limit,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
