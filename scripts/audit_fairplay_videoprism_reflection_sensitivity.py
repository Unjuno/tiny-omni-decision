"""Train-only CPU check for frozen VideoPrism response to horizontal reflection."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ["JAX_PLATFORMS"] = "cpu"

import jax
import jax.numpy as jnp
import numpy as np
import tensorflow as tf

SAMPLE_IDS = ("000383", "001032", "001289")
REPOSITORY = "facebookresearch/FAIR-Play"
REVISION = "2666d6caf2d126ae43a84841e94e0c9ae24b3e2d"
SPLIT_REPOSITORY = "SheldonTsui/PseudoBinaural_CVPR2021"
SPLIT_REVISION = "87f7be08d41748995c561ad1dc7bda453d4ee553"
MODEL_ID = "google/videoprism-base-f16r288"
MODEL_REVISION = "be719a406d563b66f0ac969e7c94bab8e997c81a"
SOURCE_COMMIT = "c6eba0ece3dd49a24ffc44582966997a4a59f1d8"
CHECKPOINT_SHA256 = "61fa62eedbe4f8d4ba76a99a8b79abd0137426a4931c48204ab70446b6411f29"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    a, b = left.astype(np.float64).ravel(), right.astype(np.float64).ravel()
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator == 0:
        return 0.0
    return float(np.dot(a, b) / denominator)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--media-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--videoprism-source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    args = parser.parse_args()
    media_dir = args.media_dir.resolve(strict=True)
    source_root = args.videoprism_source.resolve(strict=True)
    checkpoint = args.checkpoint.resolve(strict=True)
    repo_root = args.repo_root.resolve(strict=True)
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite output: {output_dir}")
    receipt = json.loads((media_dir / "download-timing.json").read_text(encoding="utf-8"))
    if receipt["repository"] != REPOSITORY or receipt["revision"] != REVISION:
        raise ValueError("media receipt is not bound to pinned FAIR-Play revision")
    split_matches = (
        receipt["split_source"] == SPLIT_REPOSITORY
        and receipt["split_revision"] == SPLIT_REVISION
        and tuple(receipt["sample_ids"]) == SAMPLE_IDS
    )
    if not split_matches:
        raise ValueError("receipt does not match the fixed TRAIN-only clip list")
    if sha256_file(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("VideoPrism checkpoint hash mismatch")
    source_commit = subprocess.run(
        ["git", "-C", str(source_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if source_commit != SOURCE_COMMIT:
        raise ValueError("VideoPrism source commit mismatch")
    if subprocess.run(
        ["git", "-C", str(source_root), "diff", "--quiet"],
        check=False,
    ).returncode != 0:
        raise ValueError("tracked VideoPrism source files differ from the pinned commit")
    source_status = subprocess.run(
        ["git", "-C", str(source_root), "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    expected_generated = {"?? build/", "?? videoprism.egg-info/", "?? videoprism/__pycache__/"}
    if set(source_status) - expected_generated:
        raise ValueError(f"unexpected VideoPrism source worktree state: {source_status}")

    sys.path.insert(0, str(repo_root))
    from scripts.extract_frozen_videoprism_features import _decode_video, _preprocess
    sys.path.insert(0, str(source_root))
    from videoprism import models as vp

    devices = [str(device) for device in jax.devices()]
    if not devices or any("cpu" not in device.lower() for device in devices):
        raise RuntimeError(f"expected CPU-only JAX device(s), got {devices}")
    model = vp.get_model("videoprism_public_v1_base")
    variables = vp.load_pretrained_weights(
        "videoprism_public_v1_base", checkpoint_path=str(checkpoint)
    )
    encode = jax.jit(lambda video: model.apply(variables, video, train=False))
    output_dir.mkdir(parents=True, exist_ok=False)
    feature_arrays: dict[str, np.ndarray] = {}
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    for sample_id in SAMPLE_IDS:
        video_path = media_dir / f"{sample_id}.mp4"
        expected = next(item for item in receipt["measurements"] if item["id"] == sample_id)
        video_hash = sha256_file(video_path)
        if video_hash != expected["videoSHA256"].lower():
            raise ValueError(f"video hash mismatch for TRAIN clip {sample_id}")
        frames = _decode_video(video_path)
        if frames.shape != (8, 720, 1280, 3):
            raise ValueError(f"unexpected sampled frame shape for {sample_id}: {frames.shape}")
        reflected = frames[:, :, ::-1, :].copy()
        original_tensor = jnp.asarray(_preprocess(frames, tf)[None, ...])
        reflected_tensor = jnp.asarray(_preprocess(reflected, tf)[None, ...])
        infer_start = time.perf_counter()
        original_result = encode(original_tensor)
        reflected_result = encode(reflected_tensor)
        jax.tree_util.tree_map(
            lambda value: (
                value.block_until_ready()
                if hasattr(value, "block_until_ready")
                else value
            ),
            (original_result, reflected_result),
        )
        infer_seconds = time.perf_counter() - infer_start
        original_tokens = (
            original_result[0] if isinstance(original_result, tuple) else original_result
        )
        reflected_tokens = (
            reflected_result[0] if isinstance(reflected_result, tuple) else reflected_result
        )
        original = np.asarray(original_tokens, dtype=np.float32).reshape(8, 16, 16, 768)
        mirror = np.asarray(reflected_tokens, dtype=np.float32).reshape(8, 16, 16, 768)
        if not np.isfinite(original).all() or not np.isfinite(mirror).all():
            raise FloatingPointError(f"nonfinite VideoPrism output for {sample_id}")
        original_global = original.mean(axis=(1, 2))
        mirror_global = mirror.mean(axis=(1, 2))
        mirror_unflipped = mirror[:, :, ::-1, :]
        feature_arrays[f"{sample_id}_original"] = original
        feature_arrays[f"{sample_id}_reflected"] = mirror
        rows.append(
            {
                "sample_id": sample_id,
                "split": "train",
                "video_sha256": video_hash,
                "frame_shape": list(frames.shape),
                "spatial_token_shape": list(original.shape),
                "global_mean_cosine_original_vs_reflected": cosine(
                    original_global, mirror_global
                ),
                "global_mean_l2_delta": float(np.linalg.norm(original_global - mirror_global)),
                "spatial_token_cosine_same_coordinates": cosine(original, mirror),
                "spatial_token_cosine_after_horizontal_unflip": cosine(
                    original, mirror_unflipped
                ),
                "spatial_token_abs_delta_max": float(np.max(np.abs(original - mirror))),
                "seconds_decode_and_two_forwards": round(infer_seconds, 6),
            }
        )
    feature_path = output_dir / "videoprism-original-reflected-spatial-tokens.npz"
    np.savez_compressed(feature_path, **feature_arrays)
    result = {
        "status": "TRAIN_ONLY_FEATURE_SENSITIVITY_PREFLIGHT",
        "task_id": "fairplay_lr_transform_parity_v1",
        "media_repository": f"{REPOSITORY}@{REVISION}",
        "split_source": f"{SPLIT_REPOSITORY}@{SPLIT_REVISION}",
        "split": "train",
        "sample_ids": list(SAMPLE_IDS),
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "videoprism_source_commit": source_commit,
        "preexisting_generated_untracked_dirs": source_status,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "python": sys.version,
        "jax": jax.__version__,
        "tensorflow": tf.__version__,
        "devices": devices,
        "examples": rows,
        "output_npz": str(feature_path),
        "output_npz_sha256": sha256_file(feature_path),
        "output_npz_bytes": feature_path.stat().st_size,
        "total_seconds": round(time.perf_counter() - started, 6),
        "validation_or_test_media_opened": False,
        "training_or_gpu_used": False,
        "quality_metrics_computed": False,
    }
    result_path = output_dir / "result.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
