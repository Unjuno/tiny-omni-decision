from __future__ import annotations

import argparse
import hashlib
import json
import wave
from pathlib import Path
from typing import Any

import av
import numpy as np

TRAIN_SPLIT_SHA256 = "b47a45af24cab9657d4096a9f960c2e5c8afc38af15f93862ee871f4f98b3997"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_train_ids(path: Path) -> set[str]:
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != TRAIN_SPLIT_SHA256:
        raise ValueError("split1 train index hash does not match the pinned revision")
    return {
        Path(line.strip()).stem
        for line in payload.decode("utf-8").splitlines()
        if line.strip()
    }


def rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))


def audit_audio(path: Path, expected_sha256: str) -> dict[str, Any]:
    actual_sha256 = sha256_file(path)
    if actual_sha256 != expected_sha256.lower():
        raise ValueError(f"audio hash mismatch for {path.name}")
    with wave.open(str(path), "rb") as source:
        sample_rate = source.getframerate()
        channels = source.getnchannels()
        sample_width = source.getsampwidth()
        frame_count = source.getnframes()
        raw = source.readframes(frame_count)
    if channels != 2 or sample_width != 2:
        raise ValueError(f"expected 16-bit stereo PCM in {path.name}")
    pcm = np.frombuffer(raw, dtype="<i2").reshape(-1, 2).astype(np.float32) / 32768.0
    swapped = pcm[:, ::-1].copy()
    mono = pcm.mean(axis=1, dtype=np.float32)
    swapped_mono = swapped.mean(axis=1, dtype=np.float32)
    left, right = pcm[:, 0], pcm[:, 1]
    return {
        "audio_sha256": actual_sha256,
        "sample_rate_hz": sample_rate,
        "channels": channels,
        "duration_seconds": frame_count / sample_rate,
        "channel_rms": [rms(left), rms(right)],
        "side_rms": rms((left - right) / 2),
        "mid_rms": rms((left + right) / 2),
        "lr_correlation": float(
            np.corrcoef(left.astype(np.float64), right.astype(np.float64))[0, 1]
        ),
        "mono_downmix_equal_after_channel_swap": bool(np.array_equal(mono, swapped_mono)),
        "mono_downmix_max_abs_delta": float(np.max(np.abs(mono - swapped_mono))),
    }


def audit_video(path: Path, expected_sha256: str) -> dict[str, Any]:
    actual_sha256 = sha256_file(path)
    if actual_sha256 != expected_sha256.lower():
        raise ValueError(f"video hash mismatch for {path.name}")
    container = av.open(str(path))
    stream = container.streams.video[0]
    sampled_frames = []
    frame_count = 0
    for frame in container.decode(stream):
        if frame_count in {0, 150, 299}:
            rgb = frame.to_ndarray(format="rgb24")
            reflected = rgb[:, ::-1, :]
            if not np.array_equal(reflected[:, ::-1, :], rgb):
                raise ValueError(f"horizontal reflection is not involutive at frame {frame_count}")
            sampled_frames.append(
                {
                    "index": frame_count,
                    "shape": list(rgb.shape),
                    "double_reflection_exact": True,
                }
            )
        frame_count += 1
    if not sampled_frames:
        raise ValueError(f"no video frames decoded from {path.name}")
    return {
        "video_sha256": actual_sha256,
        "decoded_frame_count": frame_count,
        "resolution": [stream.codec_context.width, stream.codec_context.height],
        "sampled_frames": sampled_frames,
    }


def build_audit(media_dir: Path, split_path: Path, receipt_path: Path) -> dict[str, Any]:
    train_ids = read_train_ids(split_path)
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt["revision"] != "2666d6caf2d126ae43a84841e94e0c9ae24b3e2d":
        raise ValueError("media receipt source revision mismatch")
    if receipt["split_revision"] != "87f7be08d41748995c561ad1dc7bda453d4ee553":
        raise ValueError("media receipt split revision mismatch")
    rows = []
    for item in receipt["measurements"]:
        clip_id = item["id"]
        if clip_id not in train_ids:
            raise ValueError(f"refusing to audit non-train clip {clip_id}")
        rows.append(
            {
                "clip_id": clip_id,
                "split": "split1/train",
                **audit_audio(media_dir / f"{clip_id}.wav", item["audioSHA256"]),
                **audit_video(media_dir / f"{clip_id}.mp4", item["videoSHA256"]),
            }
        )
    return {
        "schema_version": 1,
        "status": "PASS_TRAIN_MEDIA_TRANSFORM_PREFLIGHT_ONLY",
        "source_revision": receipt["revision"],
        "group_split_revision": receipt["split_revision"],
        "train_split_sha256": TRAIN_SPLIT_SHA256,
        "mode": "CPU-only; existing train clips; no model, GPU, validation or test media",
        "clip_count": len(rows),
        "examples": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit FAIR-Play stereo/flip transform invariants")
    parser.add_argument("--media-dir", required=True, type=Path)
    parser.add_argument("--train-split", required=True, type=Path)
    parser.add_argument("--download-receipt", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = build_audit(args.media_dir, args.train_split, args.download_receipt)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
