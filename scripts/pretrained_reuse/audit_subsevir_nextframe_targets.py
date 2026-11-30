"""Audit next-frame target difficulty on the frozen sub-SEVIR train split.

This is a data-only persistence/extrapolation diagnostic. It intentionally reads
only Zarr ``features``, ``id`` and ``n_channel`` arrays; label arrays are never
opened. Validation and sealed-audit IDs are rejected.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

EXPECTED_SPLIT_SHA256 = "2efe68a530b9a1a1ef3b6bf6aef4edd913f0f36af9f1d34cf898ac414b9092a7"
EXPECTED_ZMETADATA_SHA256 = "cdcef87021e848a08f661e7caa30abb7a31810d7326f7c9a286c468d0523101a"
EXPECTED_SOURCE_MANIFEST_SHA256 = "3adcaf1713a562772ff44ba0bbf15533c411eb187699b96d0764139745e46b4b"
TARGET_RE = re.compile(r"^(?P<event>[^:]+):target-(?P<index>[0-9]+)$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def paired_group_bootstrap(
    left: dict[str, list[float]], right: dict[str, list[float]], *, seed: int, replicates: int
) -> dict[str, float]:
    """Percentile interval for (right - left), resampling whole source groups."""
    groups = sorted(set(left) & set(right))
    if not groups or set(left) != set(right):
        raise ValueError("left/right must contain the same nonempty source groups")
    left_values = np.asarray([np.mean(left[group]) for group in groups], dtype=np.float64)
    right_values = np.asarray([np.mean(right[group]) for group in groups], dtype=np.float64)
    delta = right_values - left_values
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        sample = rng.integers(0, len(groups), size=len(groups))
        draws[index] = delta[sample].mean()
    low, high = np.quantile(draws, [0.025, 0.975])
    return {
        "group_count": len(groups),
        "mean_delta": float(delta.mean()),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "replicates": replicates,
        "seed": seed,
        "interval": "percentile 95% over paired source-group means",
    }


def _load_frozen_train_ids(split_path: Path) -> tuple[dict[str, Any], list[str], str]:
    raw = split_path.read_bytes()
    split_sha = hashlib.sha256(raw).hexdigest()
    if split_sha != EXPECTED_SPLIT_SHA256:
        raise ValueError(f"frozen source-group split hash mismatch: {split_sha}")
    split = json.loads(raw)
    ids = split["splits"]["train"]["sample_ids"]
    id_sha = hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()
    if len(ids) != 9032 or len(ids) != len(set(ids)):
        raise ValueError("frozen train sample IDs have unexpected count or duplicates")
    validation = split["splits"]["validation"]
    if set(ids).intersection(validation["sample_ids"]):
        raise ValueError("train/validation sample overlap")
    if set(split["splits"]["train"]["group_ids"]).intersection(validation["group_ids"]):
        raise ValueError("train/validation source-group overlap")
    if set(split["splits"]["train"]["event_ids"]).intersection(validation["event_ids"]):
        raise ValueError("train/validation event overlap")
    if split.get("labels_or_predictions_read") is not False:
        raise ValueError("frozen split receipt does not certify label-free construction")
    return split, ids, id_sha


def audit(
    zarr_path: Path,
    split_path: Path,
    source_manifest_path: Path,
    *,
    seed: int = 17,
    replicates: int = 5000,
) -> dict[str, Any]:
    import zarr
    from numcodecs import blosc

    blosc.set_nthreads(1)
    metadata_path = zarr_path / ".zmetadata"
    zmetadata_sha = sha256_file(metadata_path)
    if zmetadata_sha != EXPECTED_ZMETADATA_SHA256:
        raise ValueError(f"Zarr metadata hash mismatch: {zmetadata_sha}")
    source_manifest_sha = sha256_file(source_manifest_path)
    if source_manifest_sha != EXPECTED_SOURCE_MANIFEST_SHA256:
        raise ValueError(f"source manifest hash mismatch: {source_manifest_sha}")
    split, sample_ids, train_id_sha = _load_frozen_train_ids(split_path)
    if split.get("source_manifest_sha256") != source_manifest_sha:
        raise ValueError("frozen split does not point to the supplied source manifest")
    train_groups = set(split["splits"]["train"]["group_ids"])
    event_to_group = split["event_group_ids"]
    rows: list[tuple[str, int, str]] = []
    for sample_id in sample_ids:
        match = TARGET_RE.fullmatch(sample_id)
        if match is None:
            raise ValueError(f"unrecognized frozen sample ID: {sample_id}")
        event_id, target_index = match.group("event"), int(match.group("index"))
        group_id = event_to_group.get(event_id)
        if group_id not in train_groups:
            raise ValueError(f"train sample references non-train group: {sample_id}")
        if target_index < 2:
            raise ValueError(f"insufficient history for target: {sample_id}")
        rows.append((event_id, target_index, group_id))

    root = zarr.open_group(str(zarr_path), mode="r")
    available = set(root.array_keys())
    required = {"features", "id", "n_channel"}
    if not required.issubset(available):
        raise ValueError(f"missing required feature arrays: {sorted(required - available)}")
    channels = [str(value) for value in root["n_channel"][:].tolist()]
    features, event_ids = root["features"], root["id"]
    if features.shape != (60000, 48, 48, 4) or len(channels) != 4:
        raise ValueError("unexpected frozen Zarr feature shape or channel metadata")
    # Verify each target and its two predecessor frames belong to the event named
    # by the frozen train sample ID. Only the event-id array is consulted here.
    event_decode_cache: dict[int, str] = {}
    for event_id, target, _ in rows:
        for row_index in (target - 2, target - 1, target):
            observed = event_decode_cache.get(row_index)
            if observed is None:
                observed = str(event_ids[row_index])
                event_decode_cache[row_index] = observed
            if observed != event_id:
                raise ValueError(
                    f"sample event/row mismatch at {row_index}: {event_id} != {observed}"
                )

    group_ids = sorted(train_groups)
    grouped: dict[str, dict[str, dict[str, list[float]]]] = {
        name: {channel: defaultdict(list) for channel in channels}
        for name in ("persistence", "linear_extrapolation")
    }
    zero_counts = {channel: 0 for channel in channels}
    finite_counts = {channel: 0 for channel in channels}
    pixel_counts = {channel: 0 for channel in channels}
    exact_persist_pixels = {channel: 0 for channel in channels}
    changed_pixels = {channel: 0 for channel in channels}
    nonfinite_targets = {channel: 0 for channel in channels}
    n = len(rows)
    # Sort rows so the compressed Zarr chunks are read coherently and once per
    # batch. No labels, cached model outputs, validation, or sealed-audit data
    # are accessed by this loop.
    rows.sort(key=lambda item: item[1])
    for start in range(0, n, 128):
        batch_rows = rows[start : start + 128]
        frame_indices = sorted(
            {idx for _, target, _ in batch_rows for idx in (target - 2, target - 1, target)}
        )
        batch = np.asarray(features.oindex[frame_indices, :, :, :], dtype=np.float32)
        lookup = {row_index: batch[pos] for pos, row_index in enumerate(frame_indices)}
        for _, target, group_id in batch_rows:
            older, previous, truth = (lookup[target - 2], lookup[target - 1], lookup[target])
            predictions = {
                "persistence": previous,
                "linear_extrapolation": 2.0 * previous - older,
            }
            for channel_index, channel in enumerate(channels):
                y = truth[:, :, channel_index]
                prev = previous[:, :, channel_index]
                old = older[:, :, channel_index]
                valid = np.isfinite(y) & np.isfinite(prev) & np.isfinite(old)
                nonfinite_targets[channel] += int((~np.isfinite(y)).sum())
                finite_counts[channel] += int(valid.sum())
                pixel_counts[channel] += int(valid.size)
                zero_counts[channel] += int((y[valid] == 0).sum())
                exact_persist_pixels[channel] += int((y[valid] == prev[valid]).sum())
                changed_pixels[channel] += int((y[valid] != prev[valid]).sum())
                if not valid.any():
                    continue
                for name, prediction in predictions.items():
                    pred_channel = prediction[:, :, channel_index]
                    pred_valid = valid & np.isfinite(pred_channel)
                    if pred_valid.sum() != valid.sum():
                        raise ValueError(f"non-finite forecast for {channel}")
                    mae = float(np.abs(y[valid] - pred_channel[valid]).mean())
                    grouped[name][channel][group_id].append(mae)

    result_channels: dict[str, Any] = {}
    for channel in channels:
        p_groups = dict(grouped["persistence"][channel])
        e_groups = dict(grouped["linear_extrapolation"][channel])
        if set(p_groups) != train_groups or set(e_groups) != train_groups:
            raise ValueError(f"one or more train source groups lack usable targets for {channel}")
        p_means = np.asarray([np.mean(p_groups[g]) for g in group_ids], dtype=np.float64)
        e_means = np.asarray([np.mean(e_groups[g]) for g in group_ids], dtype=np.float64)
        valid_pixels = finite_counts[channel]
        result_channels[channel] = {
            "target_count": n,
            "source_groups": len(train_groups),
            "persistence_group_macro_mae": float(p_means.mean()),
            "linear_extrapolation_group_macro_mae": float(e_means.mean()),
            "linear_minus_persistence_group_macro_mae": float((e_means - p_means).mean()),
            "paired_group_bootstrap_linear_minus_persistence": paired_group_bootstrap(
                p_groups, e_groups, seed=seed, replicates=replicates
            ),
            "valid_pixel_fraction": float(valid_pixels / pixel_counts[channel]),
            "nonfinite_target_pixels": nonfinite_targets[channel],
            "zero_target_fraction_among_finite": float(zero_counts[channel] / valid_pixels),
            "exactly_persistent_pixel_fraction": float(
                exact_persist_pixels[channel] / valid_pixels
            ),
            "changed_pixel_fraction": float(changed_pixels[channel] / valid_pixels),
        }
    return {
        "schema_version": 1,
        "status": "complete_data_only_train_split_diagnostic",
        "scope": (
            "preprocessed next-frame channel-array persistence vs fixed linear extrapolation; "
            "not a model evaluation"
        ),
        "split_file_sha256": sha256_file(split_path),
        "source_manifest_sha256": source_manifest_sha,
        "train_sample_ids_sha256_newline_delimited": train_id_sha,
        "zarr_metadata_sha256": zmetadata_sha,
        "train_samples": len(sample_ids),
        "unique_target_rows": len({target for _, target, _ in rows}),
        "unique_events": len({event for event, _, _ in rows}),
        "unique_source_groups": len(train_groups),
        "source_groups_without_observations": 0,
        "channels": channels,
        "diagnostic": {
            "comparators": [
                "last-frame persistence: x[t+1] = x[t]",
                "fixed linear extrapolation: x[t+1] = 2*x[t] - x[t-1]",
            ],
            "metric": "per-frame mean absolute pixel error, then source-group macro mean",
            "bootstrap": {
                "replicates": replicates,
                "seed": seed,
                "unit": "source group",
                "interval": "percentile 95%",
            },
            "task_labels_read": False,
            "validation_ids_or_features_read": False,
            "sealed_audit_read": False,
            "model_or_checkpoint_loaded": False,
            "gpu_used": False,
        },
        "per_channel": result_channels,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zarr", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--replicates", type=int, default=5000)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite existing output: {args.output}")
    if args.replicates <= 0:
        raise SystemExit("--replicates must be positive")
    result = audit(
        args.zarr,
        args.split,
        args.source_manifest,
        seed=args.seed,
        replicates=args.replicates,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "samples": result["train_samples"],
                "groups": result["unique_source_groups"],
            }
        )
    )


if __name__ == "__main__":
    main()
