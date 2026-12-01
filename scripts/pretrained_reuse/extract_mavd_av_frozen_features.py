"""Extract pinned frozen AST audio and DINOv2 video features from MAVD clips."""

from __future__ import annotations

import argparse
import bisect
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import platform
import re
import time
import zipfile
from pathlib import Path
from typing import Any

import av
import numpy as np
import torch
from PIL import Image
from transformers import (
    ASTFeatureExtractor,
    ASTForAudioClassification,
    AutoImageProcessor,
    AutoModel,
)

AST_REVISION = "MIT/ast-finetuned-audioset-10-10-0.4593@f826b80d28226b62986cc218e5cec390b1096902"
DINO_REVISION = "facebook/dinov2-small@ed25f3a31f01632728cabb09d1542f84ab7b0056"
AST_SHA256 = "ae0c1e2ad4e1381d851fa9bf298ba13ebc9c5a914cdee2dbe427a6583869924d"
DINO_SHA256 = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
FRAME_TIMES_SECONDS = (0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5)
CLIP_DURATION_SECONDS = 10.0
REQUIRED_MEDIA_ARCHIVES = {
    "audio_train.zip",
    "audio_validate.zip",
    "audio_test.zip",
    "video_train.zip",
    "video_validate.zip",
    "video_test.zip",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def md5_file(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_download_manifest(
    archive_paths: list[Path], manifest_path: Path
) -> list[dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if (
        manifest.get("source") != "MAVD-traffic"
        or manifest.get("doi") != "10.5281/zenodo.4741232"
        or manifest.get("version") != "0.1.0"
        or manifest.get("license") != "CC BY 4.0"
    ):
        raise ValueError("download manifest is not the pinned MAVD-traffic CC BY 4.0 record")
    expected_files = {
        str(row["name"]): row for row in manifest.get("files", [])
    }
    actual_names = {path.name for path in archive_paths}
    if actual_names != REQUIRED_MEDIA_ARCHIVES:
        raise ValueError("feature extraction requires all six pinned MAVD media archives")
    if set(expected_files) != REQUIRED_MEDIA_ARCHIVES:
        raise ValueError("download manifest does not contain exactly the six MAVD media archives")
    receipts = []
    for path in archive_paths:
        expected = expected_files.get(path.name)
        if expected is None:
            raise ValueError(f"download manifest does not pin archive: {path.name}")
        actual = {
            "bytes": path.stat().st_size,
            "md5": md5_file(path),
            "sha256": sha256_file(path),
        }
        if actual["bytes"] != int(expected["bytes"]):
            raise ValueError(f"archive size differs from verified download manifest: {path.name}")
        if actual["md5"] != str(expected["expected_md5"]).lower():
            raise ValueError(f"official Zenodo MD5 mismatch: {path.name}")
        if actual["sha256"] != str(expected["sha256"]).lower():
            raise ValueError(f"download-manifest SHA-256 mismatch: {path.name}")
        receipts.append({"path": str(path), **actual})
    return receipts


def pool_ast_temporal_tokens(hidden: torch.Tensor, *, bins: int = 10) -> torch.Tensor:
    """Pool AST's frequency-by-time patch grid into evenly sized time bins."""
    if hidden.ndim != 3 or bins < 1:
        raise ValueError("AST hidden states must be [batch, tokens, hidden] and bins positive")
    patch_tokens = hidden.shape[1] - 2
    frequency_patches = 12
    if patch_tokens <= 0 or patch_tokens % frequency_patches:
        raise ValueError(f"unexpected AST patch token count: {patch_tokens}")
    time_patches = patch_tokens // frequency_patches
    temporal = hidden[:, 2:, :].reshape(
        hidden.shape[0], frequency_patches, time_patches, hidden.shape[-1]
    ).mean(dim=1)
    if bins > time_patches:
        raise ValueError("time-bin count cannot exceed the AST time-patch count")
    pooled = torch.stack(
        [part.mean(dim=1) for part in torch.tensor_split(temporal, bins, dim=1)], dim=1
    )
    if not torch.isfinite(pooled).all():
        raise ValueError("AST temporal pooling produced non-finite features")
    return pooled


def mavd_source_and_offset(clip_id: str) -> tuple[str, float]:
    """Map Urbansas' 10-second split ID to its original MAVD recording offset."""
    match = re.fullmatch(r"(.+_[0-9]+)_([0-9]+)", clip_id)
    if match is None:
        raise ValueError(f"MAVD clip ID must end in a numeric split index: {clip_id!r}")
    source_stem, split_index = match.groups()
    return source_stem, int(split_index) * CLIP_DURATION_SECONDS


def decode_audio_16khz_mono(
    payload: bytes,
    *,
    expected_samples: int | None = 160_000,
    start_time_seconds: float = 0.0,
) -> np.ndarray:
    """Decode a mono crop or full recording from a MAVD FLAC/WAV source."""
    container = av.open(io.BytesIO(payload))
    stream = next((item for item in container.streams if item.type == "audio"), None)
    if stream is None:
        raise ValueError("audio payload has no audio stream")
    if start_time_seconds < 0:
        raise ValueError("audio crop start must be nonnegative")
    if start_time_seconds:
        container.seek(
            int(start_time_seconds / float(stream.time_base)),
            stream=stream,
            backward=True,
        )
    resampler = av.AudioResampler(format="fltp", layout="mono", rate=16_000)
    chunks = []
    crop_end = (
        start_time_seconds + expected_samples / 16_000
        if expected_samples is not None
        else float("inf")
    )
    for frame in container.decode(stream):
        converted = resampler.resample(frame)
        if converted is None:
            continue
        for output in converted if isinstance(converted, list) else [converted]:
            samples = output.to_ndarray().reshape(-1)
            if expected_samples is None and start_time_seconds == 0:
                chunks.append(samples)
                continue
            if output.pts is None or output.time_base is None:
                raise ValueError("audio decoder returned a frame without a timestamp")
            frame_start = float(output.pts * output.time_base)
            left = max(0, int(np.ceil((start_time_seconds - frame_start) * 16_000)))
            right = min(len(samples), int(np.ceil((crop_end - frame_start) * 16_000)))
            if right > left:
                chunks.append(samples[left:right])
            if frame_start >= crop_end:
                break
        if (
            expected_samples is not None
            and chunks
            and sum(len(chunk) for chunk in chunks) >= expected_samples
        ):
            break
    tail = resampler.resample(None)
    if tail is not None:
        for output in tail if isinstance(tail, list) else [tail]:
            chunks.append(output.to_ndarray().reshape(-1))
    container.close()
    if not chunks:
        raise ValueError("audio decoder returned no samples")
    waveform = np.concatenate(chunks).astype(np.float32, copy=False)
    if expected_samples is not None:
        waveform = waveform[:expected_samples]
        if len(waveform) < expected_samples:
            waveform = np.pad(waveform, (0, expected_samples - len(waveform)))
    if not np.isfinite(waveform).all():
        raise ValueError("decoded audio contains non-finite samples")
    return waveform


def decode_video_frames(
    payload: bytes, *, start_time_seconds: float = 0.0
) -> list[Image.Image]:
    """Decode nearest frames at fixed centers within one 10-second MAVD crop."""
    container = av.open(io.BytesIO(payload))
    stream = next((item for item in container.streams if item.type == "video"), None)
    if stream is None:
        raise ValueError("video payload has no video stream")
    if start_time_seconds < 0:
        raise ValueError("video crop start must be nonnegative")
    if start_time_seconds:
        container.seek(
            int(start_time_seconds / float(stream.time_base)),
            stream=stream,
            backward=True,
        )
    selected: list[Image.Image | None] = [None] * len(FRAME_TIMES_SECONDS)
    best_delta = [float("inf")] * len(FRAME_TIMES_SECONDS)
    target_times = [start_time_seconds + target for target in FRAME_TIMES_SECONDS]
    for frame in container.decode(stream):
        if frame.pts is None or stream.time_base is None:
            continue
        timestamp = float(frame.pts * stream.time_base)
        for index, target in enumerate(target_times):
            delta = abs(timestamp - target)
            if delta < best_delta[index]:
                best_delta[index] = delta
                selected[index] = frame.to_image().convert("RGB")
        if timestamp > target_times[-1] + 1.0:
            break
    container.close()
    if any(frame is None for frame in selected):
        raise ValueError("video decoder could not provide all ten fixed-time frames")
    return [frame for frame in selected if frame is not None]


def decode_video_clips(
    payload: bytes, start_times_seconds: list[float]
) -> dict[float, list[Image.Image]]:
    """Decode one source once and select fixed-time frames for its 10-second clips."""
    if not start_times_seconds or any(start < 0 for start in start_times_seconds):
        raise ValueError("video clip starts must be a nonempty set of nonnegative times")
    starts = sorted(set(float(value) for value in start_times_seconds))
    targets = sorted(
        (start + relative, start, index)
        for start in starts
        for index, relative in enumerate(FRAME_TIMES_SECONDS)
    )
    target_times = [row[0] for row in targets]
    selected: list[Image.Image | None] = [None] * len(targets)
    best_delta = [float("inf")] * len(targets)
    container = av.open(io.BytesIO(payload))
    stream = next((item for item in container.streams if item.type == "video"), None)
    if stream is None:
        raise ValueError("video payload has no stream")
    for frame in container.decode(stream):
        if frame.pts is None or stream.time_base is None:
            continue
        timestamp = float(frame.pts * stream.time_base)
        insertion = bisect.bisect_left(target_times, timestamp)
        candidate_indices = (insertion - 1, insertion)
        image: Image.Image | None = None
        for target_index in candidate_indices:
            if not 0 <= target_index < len(targets):
                continue
            delta = abs(timestamp - target_times[target_index])
            if delta < best_delta[target_index]:
                if image is None:
                    image = frame.to_image().convert("RGB")
                best_delta[target_index] = delta
                selected[target_index] = image
        if timestamp > target_times[-1] + 1.0:
            break
    container.close()
    if any(frame is None for frame in selected):
        raise ValueError("video decoder could not provide all requested clip frames")
    result = {start: [] for start in starts}
    for (_, start, _), frame in zip(targets, selected, strict=True):
        assert frame is not None
        result[start].append(frame)
    if any(len(frames) != len(FRAME_TIMES_SECONDS) for frames in result.values()):
        raise ValueError("video crop did not produce ten frames")
    return result


def _archive_index(
    paths: list[Path], suffixes: str | tuple[str, ...]
) -> tuple[dict[str, tuple[Path, str]], list[dict[str, Any]]]:
    allowed_suffixes = {suffixes} if isinstance(suffixes, str) else set(suffixes)
    index: dict[str, tuple[Path, str]] = {}
    receipts = []
    for path in paths:
        with zipfile.ZipFile(path) as archive:
            for member in archive.namelist():
                if member.endswith("/") or Path(member).suffix.lower() not in allowed_suffixes:
                    continue
                key = Path(member).stem
                if key in index:
                    raise ValueError(
                        f"duplicate {sorted(allowed_suffixes)} basename across archives: {key}"
                    )
                index[key] = (path, member)
        receipts.append(
            {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
        )
    return index, receipts


def extract_features(
    clip_ids: list[str],
    audio_archives: list[Path],
    video_archives: list[Path],
    *,
    download_manifest_path: Path,
    ast_dir: Path,
    dino_dir: Path,
    device: torch.device,
    batch_size: int = 8,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    if len(set(clip_ids)) != len(clip_ids) or not clip_ids:
        raise ValueError("clip IDs must be unique and nonempty")
    archive_receipts = verify_download_manifest(
        audio_archives + video_archives, download_manifest_path
    )
    audio_index, audio_receipts = _archive_index(audio_archives, (".flac", ".wav"))
    video_index, video_receipts = _archive_index(video_archives, (".avi", ".mp4"))
    clip_locations = {clip_id: mavd_source_and_offset(clip_id) for clip_id in clip_ids}
    missing = {
        "audio": sorted(
            clip_id for clip_id, (source, _) in clip_locations.items() if source not in audio_index
        ),
        "video": sorted(
            clip_id for clip_id, (source, _) in clip_locations.items() if source not in video_index
        ),
    }
    if missing["audio"] or missing["video"]:
        raise ValueError(f"media archive missing required clips: {missing}")

    ast_weights = ast_dir / "model.safetensors"
    dino_weights = dino_dir / "model.safetensors"
    if sha256_file(ast_weights) != AST_SHA256 or sha256_file(dino_weights) != DINO_SHA256:
        raise ValueError("pinned frozen encoder checkpoint SHA-256 mismatch")
    ast = ASTForAudioClassification.from_pretrained(
        ast_dir, local_files_only=True, dtype=torch.float32
    ).eval().to(device)
    image_processor = AutoImageProcessor.from_pretrained(dino_dir, local_files_only=True)
    dino = (
        AutoModel.from_pretrained(dino_dir, local_files_only=True, dtype=torch.float32)
        .eval()
        .to(device)
    )
    for model in (ast, dino):
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    if sum(p.numel() for p in ast.parameters()) != 86_594_063:
        raise ValueError("AST parameter count differs from R1 audit")
    if sum(p.numel() for p in dino.parameters()) != 22_056_576:
        raise ValueError("DINOv2 parameter count differs from R1 audit")
    if any(p.requires_grad for model in (ast, dino) for p in model.parameters()):
        raise ValueError("frozen encoder contains trainable parameters")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    extraction_started = time.perf_counter()
    if importlib.util.find_spec("torchaudio") is None:
        raise RuntimeError(
            "AST feature extraction requires the R1-audited matching torchaudio runtime; "
            "the zero-filter fallback is not accepted"
        )
    torchaudio_version = importlib.metadata.version("torchaudio")
    if torchaudio_version != str(torch.__version__):
        raise RuntimeError(
            f"torchaudio {torchaudio_version} must match torch {torch.__version__}"
        )
    audio_processor = ASTFeatureExtractor.from_pretrained(ast_dir, local_files_only=True)
    clips_by_source: dict[str, list[str]] = {}
    for clip_id in clip_ids:
        source, _ = clip_locations[clip_id]
        clips_by_source.setdefault(source, []).append(clip_id)
    audio_out: dict[str, np.ndarray] = {}
    video_out: dict[str, np.ndarray] = {}
    frames_by_clip: dict[str, int] = {}
    for source, source_clip_ids in sorted(clips_by_source.items()):
        audio_path, audio_member = audio_index[source]
        with zipfile.ZipFile(audio_path) as archive:
            audio_payload = archive.read(audio_member)
        audio_recording = decode_audio_16khz_mono(
            audio_payload, expected_samples=None
        )
        for start in range(0, len(source_clip_ids), batch_size):
            batch_ids = source_clip_ids[start : start + batch_size]
            waveforms = []
            for clip_id in batch_ids:
                offset = int(clip_locations[clip_id][1] * 16_000)
                waveform = audio_recording[offset : offset + 160_000]
                if len(waveform) < 160_000:
                    waveform = np.pad(waveform, (0, 160_000 - len(waveform)))
                waveforms.append(waveform)
            inputs = audio_processor(
                waveforms, sampling_rate=16_000, return_tensors="pt", padding=True
            ).input_values.to(device)
            with torch.inference_mode():
                hidden = ast(inputs, output_hidden_states=True).hidden_states[-1]
                pooled = pool_ast_temporal_tokens(hidden, bins=len(FRAME_TIMES_SECONDS))
            for clip_id, feature in zip(batch_ids, pooled.float().cpu().numpy(), strict=True):
                audio_out[clip_id] = feature
        del audio_recording, audio_payload

        video_path, video_member = video_index[source]
        with zipfile.ZipFile(video_path) as archive:
            video_payload = archive.read(video_member)
        source_offsets = sorted({clip_locations[clip_id][1] for clip_id in source_clip_ids})
        decoded_clips = decode_video_clips(video_payload, source_offsets)
        for start in range(0, len(source_clip_ids), batch_size):
            batch_ids = source_clip_ids[start : start + batch_size]
            batch_frames = []
            for clip_id in batch_ids:
                frames = decoded_clips[clip_locations[clip_id][1]]
                frames_by_clip[clip_id] = len(frames)
                batch_frames.extend((clip_id, frame) for frame in frames)
            pixels = image_processor(
                images=[frame for _, frame in batch_frames], return_tensors="pt"
            ).pixel_values.to(device)
            with torch.inference_mode():
                hidden = dino(pixel_values=pixels).last_hidden_state
            features = hidden[:, 0, :].float().cpu().numpy()
            grouped_features: dict[str, list[np.ndarray]] = {clip_id: [] for clip_id in batch_ids}
            for (clip_id, _), feature in zip(batch_frames, features, strict=True):
                grouped_features[clip_id].append(feature)
            video_out.update(
                {
                    clip_id: np.asarray(values, dtype=np.float32)
                    for clip_id, values in grouped_features.items()
                }
            )
        del decoded_clips, video_payload
    packed = {
        clip_id: {
            "audio": audio_out[clip_id],
            "video": video_out[clip_id],
        }
        for clip_id in clip_ids
    }
    if any(value["video"].shape != (10, 384) for value in packed.values()):
        raise ValueError("DINOv2 frame feature shape mismatch")
    metadata = {
        "audio_model_revision": AST_REVISION,
        "audio_weights_sha256": AST_SHA256,
        "audio_processor_sha256": sha256_file(ast_dir / "preprocessor_config.json"),
        "audio_weights_bytes": ast_weights.stat().st_size,
        "audio_parameters": 86_594_063,
        "video_model_revision": DINO_REVISION,
        "video_weights_sha256": DINO_SHA256,
        "video_processor_sha256": sha256_file(dino_dir / "preprocessor_config.json"),
        "video_weights_bytes": dino_weights.stat().st_size,
        "video_parameters": 22_056_576,
        "encoder_parameters_total": 108_650_639,
        "trainable_encoder_parameters": 0,
        "audio_archives": audio_receipts,
        "video_archives": video_receipts,
        "download_manifest_sha256": sha256_file(download_manifest_path),
        "verified_download_archives": archive_receipts,
        "frame_times_seconds": list(FRAME_TIMES_SECONDS),
        "audio_temporal_pooling": (
            "AST 12x101 patch grid; mean over frequency then 10 equal temporal bins"
        ),
        "video_frame_pooling": "DINOv2 CLS token at nearest frame to each 1-second bin center",
        "media_windowing": (
            "MAVD clip_split_id selects a 10-second offset within original FLAC/AVI source; "
            "each audio/video recording is decoded once"
        ),
        "decoded_video_frame_counts": frames_by_clip,
        "device": str(device),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchaudio": torchaudio_version,
            "transformers": importlib.metadata.version("transformers"),
            "av": importlib.metadata.version("av"),
            "pillow": importlib.metadata.version("Pillow"),
            "cuda": torch.version.cuda,
            "attention_backend": "Transformers default eager execution",
        },
        "media_decode_backend": f"PyAV {av.__version__}",
        "feature_extraction_seconds": time.perf_counter() - extraction_started,
        "peak_cuda_allocated_bytes": (
            int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
        ),
    }
    return packed, metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--download-manifest", type=Path, required=True)
    parser.add_argument("--audio-archive", type=Path, action="append", required=True)
    parser.add_argument("--video-archive", type=Path, action="append", required=True)
    parser.add_argument("--ast-dir", type=Path, required=True)
    parser.add_argument("--dino-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite output: {args.output_dir}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    rows = [json.loads(line) for line in args.examples.read_text(encoding="utf-8").splitlines()]
    clip_ids = sorted({str(row["clip_id"]) for row in rows})
    packed, metadata = extract_features(
        clip_ids,
        args.audio_archive,
        args.video_archive,
        download_manifest_path=args.download_manifest,
        ast_dir=args.ast_dir,
        dino_dir=args.dino_dir,
        device=torch.device(args.device),
        batch_size=args.batch_size,
    )
    args.output_dir.mkdir(parents=True)
    feature_path = args.output_dir / "frozen_features.npz"
    np.savez_compressed(
        feature_path,
        clip_ids=np.asarray(clip_ids),
        audio=np.stack([packed[key]["audio"] for key in clip_ids]),
        video=np.stack([packed[key]["video"] for key in clip_ids]),
    )
    receipt = {
        **metadata,
        "example_records_sha256": sha256_file(args.examples),
        "clip_ids_sha256": hashlib.sha256("\n".join(clip_ids).encode()).hexdigest(),
        "clip_count": len(clip_ids),
        "feature_archive_bytes": feature_path.stat().st_size,
        "feature_archive_sha256": sha256_file(feature_path),
    }
    (args.output_dir / "feature-manifest.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
