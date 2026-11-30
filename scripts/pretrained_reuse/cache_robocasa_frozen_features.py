"""Cache pinned DINOv2 frame and MiniLM instruction features for RoboCasa."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import json
import platform
import subprocess
import tarfile
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

from tiny_omni_decision.dinov2_features import cls_patch_mean

DINOV2_SHA256 = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
MINILM_SHA256 = "cf1e4e2d420c664973037c3c73125d7a8fc69952495093ef8f50596f8943a433"
DINO_VISION_KEY = "robot0_agentview_left"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_archive(value: str) -> tuple[str, Path]:
    task, separator, raw_path = value.partition("=")
    if not separator or not task or not raw_path:
        raise ValueError("archive must have form TASK=PATH")
    return task, Path(raw_path)


def _embed_images(images, model, processor, device, batch_size):
    output = []
    for start in range(0, len(images), batch_size):
        resized = [
            image.resize((224, 224), Image.Resampling.BICUBIC)
            for image in images[start : start + batch_size]
        ]
        inputs = processor(
            images=resized,
            do_resize=False,
            do_center_crop=False,
            return_tensors="pt",
        ).to(device)
        tokens = model(**inputs).last_hidden_state.detach().cpu().numpy()
        output.append(cls_patch_mean(tokens))
    return np.concatenate(output, axis=0) if output else np.empty((0, 768), dtype=np.float32)


def _decode_requested_frames(archive, task, episode_index, requested):
    member_name = (
        f"lerobot/videos/chunk-000/observation.images.{DINO_VISION_KEY}/"
        f"episode_{episode_index:06d}.mp4"
    )
    stream = archive.extractfile(member_name)
    if stream is None:
        raise ValueError(f"missing video stream: {task}/{episode_index}/{DINO_VISION_KEY}")
    wanted = set(requested)
    found = {}
    container = av.open(io.BytesIO(stream.read()), mode="r")
    try:
        for frame_index, frame in enumerate(container.decode(video=0)):
            if frame_index in wanted:
                found[frame_index] = frame.to_image().convert("RGB")
            if frame_index > max(wanted, default=-1):
                break
    finally:
        container.close()
    missing = wanted - found.keys()
    if missing:
        raise ValueError(
            f"video frame indices missing for {task}/{episode_index}: {sorted(missing)[:8]}"
        )
    return found


def cache_features(
    samples_dir: Path,
    archives: list[tuple[str, Path]],
    dino_path: Path,
    text_path: Path,
    output_dir: Path,
    *,
    batch_size: int = 32,
    device_name: str = "cuda",
    max_samples: int | None = None,
) -> dict:
    if output_dir.exists():
        raise FileExistsError(output_dir)
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    dino_weights = dino_path / "model.safetensors"
    text_weights = text_path / "model.safetensors"
    if sha256_file(dino_weights) != DINOV2_SHA256:
        raise ValueError("DINOv2 checkpoint SHA-256 mismatch")
    if sha256_file(text_weights) != MINILM_SHA256:
        raise ValueError("MiniLM checkpoint SHA-256 mismatch")

    records = [
        json.loads(line)
        for line in (samples_dir / "records.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    inputs = np.load(samples_dir / "targets-and-inputs.npz", allow_pickle=False)
    if max_samples is not None:
        if max_samples < 1:
            raise ValueError("max_samples must be positive")
        records = records[:max_samples]
        selected_video_indices = inputs["video_frame_indices"][:max_samples]
    else:
        selected_video_indices = inputs["video_frame_indices"]
    if len(records) != len(selected_video_indices):
        raise ValueError("record and target-array lengths differ")
    split_config = json.loads((samples_dir / "config.json").read_text(encoding="utf-8"))
    archive_map = dict(archives)
    if set(archive_map) != set(split_config["archive_sha256"]):
        raise ValueError("archive task names differ from the frozen sample corpus")
    for task, path in archives:
        if sha256_file(path) != split_config["archive_sha256"][task]:
            raise ValueError(f"archive hash differs from sample corpus for {task}")

    frame_ids = sorted(
        {
            (record["task"], record["episode_index"], int(frame_index))
            for record, sequence in zip(records, selected_video_indices, strict=True)
            for frame_index in sequence
        }
    )
    frame_requests: dict[tuple[str, int], list[int]] = defaultdict(list)
    for task, episode_index, frame_index in frame_ids:
        frame_requests[(task, episode_index)].append(frame_index)

    started_utc = datetime.now(UTC)
    torch.set_num_threads(2)
    torch.manual_seed(17)
    np.random.seed(17)
    device = torch.device(device_name)
    started = time.perf_counter()
    dino, dino_info = AutoModel.from_pretrained(
        dino_path,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.float32,
        output_loading_info=True,
    )
    text, text_info = AutoModel.from_pretrained(
        text_path,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.float32,
        output_loading_info=True,
    )
    if any(dino_info.get(key) for key in ("missing_keys", "unexpected_keys")):
        raise ValueError("DINOv2 did not load strictly")
    if any(text_info.get(key) for key in ("missing_keys", "unexpected_keys")):
        raise ValueError("MiniLM did not load strictly")
    dino.eval().requires_grad_(False).to(device)
    text.eval().requires_grad_(False).to(device)
    processor = AutoImageProcessor.from_pretrained(
        dino_path, local_files_only=True, trust_remote_code=False
    )
    tokenizer = AutoTokenizer.from_pretrained(
        text_path, local_files_only=True, trust_remote_code=False
    )
    dino_parameters = sum(parameter.numel() for parameter in dino.parameters())
    text_parameters = sum(parameter.numel() for parameter in text.parameters())
    if dino_parameters != 22_056_576 or text_parameters != 17_389_824:
        raise ValueError("pinned encoder parameter count mismatch")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    frame_features: dict[tuple[str, int, int], np.ndarray] = {}
    frame_batch = []
    frame_batch_ids = []

    def flush_frames() -> None:
        if not frame_batch:
            return
        with torch.inference_mode():
            values = _embed_images(frame_batch, dino, processor, device, batch_size)
        if values.shape != (len(frame_batch_ids), 768) or not np.isfinite(values).all():
            raise ValueError("invalid DINOv2 feature batch")
        frame_features.update(zip(frame_batch_ids, values, strict=True))
        frame_batch.clear()
        frame_batch_ids.clear()

    for task, episode_index in sorted(frame_requests):
        with tarfile.open(archive_map[task], "r") as archive:
            decoded = _decode_requested_frames(
                archive, task, episode_index, frame_requests[(task, episode_index)]
            )
        for frame_index in sorted(decoded):
            frame_batch.append(decoded[frame_index])
            frame_batch_ids.append((task, episode_index, frame_index))
            if len(frame_batch) == batch_size:
                flush_frames()
    flush_frames()
    if set(frame_features) != set(frame_ids):
        raise ValueError("DINOv2 frame cache coverage mismatch")

    unique_instructions = sorted({record["instruction"] for record in records})
    text_features = []
    with torch.inference_mode():
        for offset in range(0, len(unique_instructions), 64):
            batch_text = unique_instructions[offset : offset + 64]
            tokens = tokenizer(
                batch_text,
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            ).to(device)
            hidden = text(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            text_features.append(pooled.detach().cpu().numpy())
    instruction_matrix = np.concatenate(text_features).astype(np.float32)
    instruction_to_id = {text_value: index for index, text_value in enumerate(unique_instructions)}
    text_ids = np.asarray(
        [instruction_to_id[record["instruction"]] for record in records], dtype=np.int32
    )
    frame_index = {key: index for index, key in enumerate(frame_ids)}
    unique_frame_matrix = np.stack([frame_features[key] for key in frame_ids]).astype(np.float16)
    sample_frame_ids = np.asarray(
        [
            [
                frame_index[(record["task"], record["episode_index"], int(frame))]
                for frame in sequence
            ]
            for record, sequence in zip(records, selected_video_indices, strict=True)
        ],
        dtype=np.int32,
    )

    output_dir.mkdir(parents=True)
    np.savez_compressed(
        output_dir / "frozen-features.npz",
        unique_video_features=unique_frame_matrix,
        sample_video_feature_ids=sample_frame_ids,
        text_features=instruction_matrix,
        sample_text_feature_ids=text_ids,
    )
    (output_dir / "records.jsonl").write_text(
        (samples_dir / "records.jsonl").read_text(encoding="utf-8"), encoding="utf-8"
    )
    feature_path = output_dir / "frozen-features.npz"
    record_path = output_dir / "records.jsonl"
    result = {
        "schema_version": 1,
        "source_samples_config_sha256": sha256_file(samples_dir / "config.json"),
        "source_records_sha256": sha256_file(samples_dir / "records.jsonl"),
        "feature_cache_sha256": sha256_file(feature_path),
        "records_sha256": sha256_file(record_path),
        "dino_checkpoint_sha256": DINOV2_SHA256,
        "dino_parameters_frozen": dino_parameters,
        "text_checkpoint_sha256": MINILM_SHA256,
        "text_parameters_frozen": text_parameters,
        "trainable_encoder_parameters": 0,
        "video_key": DINO_VISION_KEY,
        "video_feature_shape_unique_frames": list(unique_frame_matrix.shape),
        "video_feature_shape_samples": [len(records), 4, 768],
        "text_feature_shape": list(instruction_matrix.shape),
        "unique_frame_count": len(frame_ids),
        "unique_instruction_count": len(unique_instructions),
        "sample_count": len(records),
        "max_samples_smoke_limit": max_samples,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "peak_vram_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
        "elapsed_seconds": time.perf_counter() - started,
        "preprocessing": "RGB; bicubic resize 224x224; DINO processor normalization; no crop",
        "text_pooling": "attention-mask mean, no L2 normalization, max length 128",
        "loaded_strictly": True,
        "model_parameters_frozen": True,
        "python": platform.python_version(),
        "versions": {
            package: importlib.metadata.version(package)
            for package in ("torch", "transformers", "numpy", "Pillow", "av")
        },
        "started_utc": started_utc.isoformat(),
        "runner_sha256": sha256_file(Path(__file__)),
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }
    (output_dir / "result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--archive", action="append", required=True, metavar="TASK=PATH")
    parser.add_argument("--dino-model", type=Path, required=True)
    parser.add_argument("--text-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-samples", type=int)
    args = parser.parse_args()
    archives = [parse_archive(value) for value in args.archive]
    result = cache_features(
        args.samples,
        archives,
        args.dino_model,
        args.text_model,
        args.output,
        batch_size=args.batch_size,
        device_name=args.device,
        max_samples=args.max_samples,
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
