"""Train-only CPU check that EfficientAT can retain FAIR-Play stereo order."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchaudio

SAMPLE_IDS = ("000383", "001032", "001289")
REPOSITORY = "facebookresearch/FAIR-Play"
REVISION = "2666d6caf2d126ae43a84841e94e0c9ae24b3e2d"
SPLIT_REPOSITORY = "SheldonTsui/PseudoBinaural_CVPR2021"
SPLIT_REVISION = "87f7be08d41748995c561ad1dc7bda453d4ee553"
WEIGHT_SHA256 = "49b0e63577021994257b3de2ac5f1686d71554b93c8149f9d2568ad5760b904e"
SOURCE_COMMIT = "a425fdce92572e602a1d5634799bd9f1f2efa806"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_stereo(path: Path) -> tuple[int, np.ndarray]:
    with wave.open(str(path), "rb") as stream:
        rate = stream.getframerate()
        channels = stream.getnchannels()
        width = stream.getsampwidth()
        frames = stream.getnframes()
        raw = stream.readframes(frames)
    if channels != 2 or width not in (2, 4):
        raise ValueError("the pinned FAIR-Play WAV must be 16/32-bit stereo")
    dtype = "<i2" if width == 2 else "<i4"
    scale = 32768.0 if width == 2 else 2147483648.0
    samples = np.frombuffer(raw, dtype=dtype).astype(np.float32) / scale
    stereo = samples.reshape(-1, 2)
    if not np.isfinite(stereo).all() or not len(stereo):
        raise ValueError("invalid stereo samples")
    return rate, stereo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--media-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--efficientat-source", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    media_dir = args.media_dir.resolve(strict=True)
    source_root = args.efficientat_source.resolve(strict=True)
    weights = args.weights.resolve(strict=True)
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite output: {output_dir}")

    receipt = json.loads((media_dir / "download-timing.json").read_text(encoding="utf-8"))
    if receipt["repository"] != REPOSITORY or receipt["revision"] != REVISION:
        raise ValueError("media receipt is not bound to pinned FAIR-Play revision")
    split_source_matches = (
        receipt["split_source"] == SPLIT_REPOSITORY
        and receipt["split_revision"] == SPLIT_REVISION
    )
    if not split_source_matches:
        raise ValueError("media receipt is not bound to pinned train/validation split source")
    if tuple(receipt["sample_ids"]) != SAMPLE_IDS:
        raise ValueError("media receipt sample order differs from fixed TRAIN-only IDs")
    if sha256_file(weights) != WEIGHT_SHA256:
        raise ValueError("EfficientAT checkpoint hash mismatch")
    commit = subprocess.run(
        ["git", "-C", str(source_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if commit != SOURCE_COMMIT:
        raise ValueError("EfficientAT source commit mismatch")
    if subprocess.run(
        ["git", "-C", str(source_root), "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip():
        raise ValueError("EfficientAT source checkout must be clean")
    output_dir.mkdir(parents=True, exist_ok=False)

    sys.path.insert(0, str(source_root))
    from models.dymn.model import get_model
    from models.preprocess import AugmentMelSTFT

    device = torch.device("cpu")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    model = get_model(width_mult=0.4, pretrained_name=None, T_max=1.0)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    model.eval().requires_grad_(False)
    mel = AugmentMelSTFT(freqm=0, timem=0).eval().requires_grad_(False)
    feature_arrays: dict[str, np.ndarray] = {}
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    with torch.inference_mode():
        for sample_id in SAMPLE_IDS:
            audio_path = media_dir / f"{sample_id}.wav"
            expected = next(item for item in receipt["measurements"] if item["id"] == sample_id)
            audio_hash = sha256_file(audio_path)
            if audio_hash != expected["audioSHA256"].lower():
                raise ValueError(f"audio hash mismatch for TRAIN clip {sample_id}")
            rate, stereo = read_stereo(audio_path)
            channel_features = []
            channel_seconds = []
            for channel in (0, 1):
                waveform = torch.from_numpy(stereo[:, channel].copy()).unsqueeze(0)
                if rate != 32000:
                    waveform = torchaudio.functional.resample(waveform, rate, 32000)
                features = mel(waveform)
                start = time.perf_counter()
                logits, embedding = model(features.unsqueeze(1).to(device))
                if not torch.isfinite(logits).all() or not torch.isfinite(embedding).all():
                    raise FloatingPointError(f"nonfinite EfficientAT output for {sample_id}")
                channel_seconds.append(time.perf_counter() - start)
                channel_features.append(embedding.squeeze(0).cpu().numpy().astype(np.float32))
            ordered = np.stack(channel_features)
            swapped = ordered[::-1].copy()
            pooled = ordered.mean(axis=0)
            swapped_pooled = swapped.mean(axis=0)
            if not np.array_equal(pooled, swapped_pooled):
                raise AssertionError("mean-pooled stereo features should be swap invariant")
            if np.array_equal(ordered, swapped):
                raise AssertionError("ordered channel features unexpectedly lost stereo order")
            feature_arrays[sample_id] = ordered
            rows.append(
                {
                    "sample_id": sample_id,
                    "split": "train",
                    "audio_sha256": audio_hash,
                    "sample_rate_hz": rate,
                    "stereo_shape": list(stereo.shape),
                    "per_channel_embedding_shape": list(ordered.shape),
                    "ordered_swap_delta_l2": float(np.linalg.vector_norm(ordered - swapped)),
                    "ordered_swap_delta_abs_max": float(np.max(np.abs(ordered - swapped))),
                    "mean_pooled_original_equals_swapped": True,
                    "forward_seconds_per_channel": [round(value, 6) for value in channel_seconds],
                }
            )
    feature_path = output_dir / "efficientat-stereo-order-features.npz"
    np.savez_compressed(feature_path, **feature_arrays)
    result = {
        "status": "TRAIN_ONLY_FEATURE_SENSITIVITY_PREFLIGHT",
        "task_id": "fairplay_lr_transform_parity_v1",
        "media_repository": f"{REPOSITORY}@{REVISION}",
        "split_source": f"{SPLIT_REPOSITORY}@{SPLIT_REVISION}",
        "split": "train",
        "sample_ids": list(SAMPLE_IDS),
        "checkpoint_sha256": WEIGHT_SHA256,
        "source_commit": commit,
        "torch": torch.__version__,
        "torchaudio": torchaudio.__version__,
        "device": str(device),
        "frozen_encoder_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "all_encoder_parameters_frozen": all(
            not parameter.requires_grad for parameter in model.parameters()
        ),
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
