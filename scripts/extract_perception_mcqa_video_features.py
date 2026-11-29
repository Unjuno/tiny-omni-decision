"""Cache pinned VideoPrism-B framewise features for the frozen MCQA video corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import numpy as np

from scripts.acquire_perception_mcqa_video_media import sha256_ids
from scripts.audit_perception_mcqa_data_quality import SOURCE_REVISION
from scripts.extract_frozen_videoprism_features import (
    CHECKPOINT_SHA256,
    FRAME_COUNT,
    FRAME_SIZE,
    MODEL_REVISION,
    SOURCE_COMMIT,
    _apply_temporal_order,
    _decode_video,
    _preprocess,
    sha256_file,
)
from scripts.extract_videoprism_framewise_features import pool_framewise_tokens

MODEL_ID = "google/videoprism-base-f16r288"
MODEL_PARAMETERS = 114_365_184


def _jsonl_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def validate_feature_manifest(value: dict[str, Any]) -> list[dict[str, Any]]:
    if value.get("format") != "perception_test_video_text_feature_manifest_v1":
        raise ValueError("unexpected Perception feature manifest")
    if value.get("source_revision") != SOURCE_REVISION:
        raise ValueError("Perception source revision differs from pinned annotations")
    records = value.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("feature manifest must contain media records")
    seen: set[tuple[str, str]] = set()
    video_ids = {"train": set(), "validation": set()}
    group_hashes = {"train": set(), "validation": set()}
    for record in records:
        split = record.get("split")
        key = (str(split), str(record.get("video_id")))
        if split not in group_hashes or key in seen:
            raise ValueError("unknown split or duplicate video in feature manifest")
        seen.add(key)
        video_ids[split].add(key[1])
        group_hashes[split].add(str(record.get("media_sha256")))
        media_path = record["media_path"]
        is_absolute = isinstance(media_path, str) and (
            Path(media_path).is_absolute()
            or PurePosixPath(media_path).is_absolute()
            or PureWindowsPath(media_path).is_absolute()
        )
        if not is_absolute or record["media_bytes"] < 1:
            raise ValueError("feature media path and byte count must be absolute and positive")
        if len(str(record["media_sha256"])) != 64:
            raise ValueError("invalid media SHA-256")
    if group_hashes["train"] & group_hashes["validation"]:
        raise ValueError("train/validation media identities overlap")
    if video_ids["train"] & video_ids["validation"]:
        raise ValueError("train/validation video IDs overlap")
    counts = value.get("counts", {})
    id_hashes = value.get("video_id_list_sha256_sorted", {})
    for split in ("train", "validation"):
        if counts.get(split, {}).get("videos") != sum(row["split"] == split for row in records):
            raise ValueError(f"{split} video count differs from manifest records")
        if id_hashes.get(split) != sha256_ids(video_ids[split]):
            raise ValueError(f"{split} video ID hash differs from manifest records")
    return records


def select_feature_records(records: list[dict[str, Any]], *, smoke: bool) -> list[dict[str, Any]]:
    if not smoke:
        return records
    selected = []
    for split in ("train", "validation"):
        match = next((row for row in records if row["split"] == split), None)
        if match is None:
            raise ValueError(f"smoke manifest is missing the {split} split")
        selected.append(match)
    return selected


def _write_json_atomic(path: Path, value: Any) -> None:
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def _feature_sha(path: Path) -> str:
    return sha256_file(path)


def _load_progress(
    output: Path, records: list[dict[str, Any]]
) -> dict[tuple[str, str], dict[str, Any]]:
    progress_path = output / "feature_progress.jsonl"
    if not progress_path.exists():
        return {}
    expected = {(row["split"], row["video_id"]): row for row in records}
    done: dict[tuple[str, str], dict[str, Any]] = {}
    for line in progress_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        receipt = json.loads(line)
        key = (receipt["split"], receipt["video_id"])
        if key in done or key not in expected:
            raise ValueError("feature progress contains duplicate or unexpected media")
        media_row = expected[key]
        if receipt["media_sha256"] != media_row["media_sha256"]:
            raise ValueError("feature progress media hash differs from frozen manifest")
        feature_path = Path(receipt["feature_path"]).resolve(strict=True)
        if not feature_path.is_relative_to(output.resolve()):
            raise ValueError("feature progress points outside this run directory")
        if _feature_sha(feature_path) != receipt["feature_file_sha256"]:
            raise ValueError("saved feature hash differs from progress receipt")
        features = np.load(feature_path, allow_pickle=False)
        if features.shape != (FRAME_COUNT, 768) or not np.isfinite(features).all():
            raise ValueError("saved feature shape/value mismatch")
        if (
            hashlib.sha256(features.astype(np.float32, copy=False).tobytes()).hexdigest()
            != receipt["feature_tensor_sha256"]
        ):
            raise ValueError("saved feature tensor hash differs from progress receipt")
        done[key] = receipt
    return done


def run(args: argparse.Namespace) -> dict[str, Any]:
    manifest_path = args.manifest.resolve(strict=True)
    checkpoint = args.checkpoint.resolve(strict=True)
    source_root = args.source_root.resolve(strict=True)
    output = args.output.resolve()
    if sha256_file(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("VideoPrism checkpoint SHA-256 differs from pinned weights")
    source_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=source_root, check=True, capture_output=True, text=True
    ).stdout.strip()
    if source_commit != SOURCE_COMMIT:
        raise ValueError("VideoPrism source checkout differs from pinned commit")
    feature_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    all_records = validate_feature_manifest(feature_manifest)
    records = select_feature_records(all_records, smoke=args.smoke)
    code_hash = sha256_file(Path(__file__).resolve())
    config = {
        "feature_manifest_sha256": sha256_file(manifest_path),
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "upstream_source_commit": source_commit,
        "frame_count": FRAME_COUNT,
        "frame_size": FRAME_SIZE,
        "feature_layout": "one spatial-token mean per ordered frame: [8,768]",
        "preprocessing": (
            "uniform endpoint-inclusive frames; short-side resize and center crop; "
            "RGB float32 [0,1]"
        ),
        "script_sha256": code_hash,
        "smoke_only": args.smoke,
        "require_gpu": args.require_gpu,
    }

    if output.exists():
        if not args.resume:
            raise FileExistsError(f"output exists; pass --resume only for matching run: {output}")
        metadata = json.loads((output / "run-metadata.json").read_text(encoding="utf-8"))
        if metadata.get("config") != config:
            raise ValueError("resume configuration or source hashes differ")
        if metadata.get("status") == "complete":
            result_path = output / "feature-manifest.json"
            if sha256_file(result_path) != metadata.get("feature_manifest_sha256"):
                raise ValueError("completed feature manifest hash mismatch")
            return json.loads(result_path.read_text(encoding="utf-8"))
    else:
        if args.resume:
            raise FileNotFoundError("cannot resume a feature run that has not started")
        output.mkdir(parents=True)
        _write_json_atomic(
            output / "run-metadata.json",
            {
                "status": "running",
                "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "config": config,
            },
        )

    done = _load_progress(output, records)
    expected_by_key = {(row["split"], row["video_id"]): row for row in records}
    for key in done:
        row = expected_by_key[key]
        if sha256_file(Path(row["media_path"])) != row["media_sha256"]:
            raise ValueError("media changed after its feature was cached")
    if len(done) == len(records):
        result = _finalize(output, config, records, done, started=0.0, resumed=True)
        if args.smoke:
            result["status"] = "PASS_VIDEOPRISM_FEATURE_SMOKE_ONLY"
            result["scope"] = "one video per split; never use for training or quality evaluation"
        _write_json_atomic(output / "feature-manifest.json", result)
        _write_json_atomic(
            output / "run-metadata.json",
            {
                "status": "complete",
                "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "elapsed_seconds": 0.0,
                "config": config,
                "feature_manifest_sha256": sha256_file(output / "feature-manifest.json"),
            },
        )
        return result

    sys.path.insert(0, str(source_root))
    import jax
    import jax.numpy as jnp
    import psutil
    import tensorflow as tf
    from videoprism import models as vp

    devices = jax.devices()
    if args.require_gpu and not any(device.platform == "gpu" for device in devices):
        raise RuntimeError(f"GPU required for this run; JAX sees only: {[str(d) for d in devices]}")

    model = vp.get_model("videoprism_public_v1_base")
    variables = vp.load_pretrained_weights(
        "videoprism_public_v1_base", checkpoint_path=str(checkpoint)
    )
    encode = jax.jit(lambda video: model.apply(variables, video, train=False))
    process = psutil.Process()
    run_started = time.perf_counter()
    new_receipts = 0
    progress_path = output / "feature_progress.jsonl"
    for row in records:
        key = (row["split"], row["video_id"])
        if key in done:
            continue
        media_path = Path(row["media_path"]).resolve(strict=True)
        if (
            media_path.stat().st_size != row["media_bytes"]
            or sha256_file(media_path) != row["media_sha256"]
        ):
            raise ValueError(f"source media changed before feature extraction: {key}")
        decode_started = time.perf_counter()
        frames = _apply_temporal_order(_decode_video(media_path), "forward")
        decode_seconds = time.perf_counter() - decode_started
        preprocess_started = time.perf_counter()
        video = jnp.asarray(_preprocess(frames, tf)[None, ...])
        preprocess_seconds = time.perf_counter() - preprocess_started
        forward_started = time.perf_counter()
        result = encode(video)
        jax.tree_util.tree_map(
            lambda value: (
                value.block_until_ready() if hasattr(value, "block_until_ready") else value
            ),
            result,
        )
        tokens = result[0] if isinstance(result, tuple) else result
        feature = pool_framewise_tokens(np.asarray(tokens), FRAME_COUNT)
        if feature.shape != (FRAME_COUNT, 768) or not np.isfinite(feature).all():
            raise ValueError(f"invalid VideoPrism features for {key}")
        destination = output / "features" / row["split"] / f"{row['video_id']}.npy"
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_suffix(".npy.partial")
        with partial.open("wb") as stream:
            np.save(stream, feature.astype(np.float32, copy=False), allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        partial.replace(destination)
        receipt = {
            "split": row["split"],
            "video_id": row["video_id"],
            "media_sha256": row["media_sha256"],
            "feature_path": str(destination),
            "feature_file_sha256": _feature_sha(destination),
            "feature_tensor_sha256": hashlib.sha256(feature.tobytes()).hexdigest(),
            "shape": list(feature.shape),
            "decode_seconds": decode_seconds,
            "preprocess_seconds": preprocess_seconds,
            "forward_seconds": time.perf_counter() - forward_started,
        }
        with progress_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(receipt, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        done[key] = receipt
        new_receipts += 1
        if new_receipts % 32 == 0:
            print(f"encoded {len(done)} / {len(records)} videos", flush=True)

    result = _finalize(output, config, records, done, started=run_started, resumed=False)
    if args.smoke:
        result["status"] = "PASS_VIDEOPRISM_FEATURE_SMOKE_ONLY"
        result["scope"] = "one video per split; never use for training or quality evaluation"
    result.update(
        {
            "runtime": {
                "python": sys.version.split()[0],
                "jax": jax.__version__,
                "tensorflow": tf.__version__,
                "numpy": np.__version__,
                "devices": [str(device) for device in devices],
                "peak_working_set_bytes": getattr(process.memory_info(), "peak_wset", None),
            }
        }
    )
    _write_json_atomic(output / "feature-manifest.json", result)
    _write_json_atomic(
        output / "run-metadata.json",
        {
            "status": "complete",
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_seconds": time.perf_counter() - run_started,
            "config": config,
            "feature_manifest_sha256": sha256_file(output / "feature-manifest.json"),
        },
    )
    return result


def _finalize(
    output: Path,
    config: dict[str, Any],
    records: list[dict[str, Any]],
    done: dict[tuple[str, str], dict[str, Any]],
    *,
    started: float,
    resumed: bool,
) -> dict[str, Any]:
    train_hashes = {row["media_sha256"] for row in records if row["split"] == "train"}
    valid_hashes = {row["media_sha256"] for row in records if row["split"] == "validation"}
    if train_hashes & valid_hashes:
        raise ValueError("video media identity overlap in completed feature cache")
    return {
        "status": "PASS_FROZEN_VIDEOPRISM_FEATURES",
        "config": config,
        "unique_videos": len(records),
        "counts": {
            split: sum(row["split"] == split for row in records)
            for split in ("train", "validation")
        },
        "train_validation_media_sha256_overlap": 0,
        "resumed": resumed,
        "elapsed_seconds_this_process": time.perf_counter() - started if started else 0.0,
        "records": [done[(row["split"], row["video_id"])] for row in records],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--require-gpu", action="store_true")
    args = parser.parse_args()
    result = run(args)
    print(json.dumps({key: value for key, value in result.items() if key != "records"}, indent=2))


if __name__ == "__main__":
    main()
