"""Verified single-video DINOv2-S feature smoke on pinned CATER TRAIN data."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import urllib.parse
import urllib.request
import zlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import PIL
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

from scripts.pretrained_reuse.audit_cater_mask_tfrecord import (
    GCS_OBJECT_URL,
    MAX_SHARD_BYTES,
    READ_CHUNK_BYTES,
    _parse_tfrecord_buffer,
    parse_example,
)

SOURCE_REVISION = "google-deepmind/multi_object_datasets@a32c3bcbb4c75cb7243894d45fb6f226cd906f65"
MODEL_REVISION = "facebook/dinov2-small@ed25f3a31f01632728cabb09d1542f84ab7b0056"
MODEL_SHA256 = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
EXPECTED_PARAMETER_COUNT = 22_056_576
INPUT_FRAME_INDICES = tuple(range(17, 25))
TARGET_FRAME = 24


def _forward_record(
    record: bytes,
    *,
    processor: Any,
    model: Any,
    device: torch.device,
) -> dict[str, Any]:
    example = parse_example(record)
    frames = np.frombuffer(example["image"], dtype=np.uint8).reshape(33, 64, 64, 3)
    images = [Image.fromarray(frames[index]) for index in INPUT_FRAME_INDICES]
    batch = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
    started = torch.cuda.Event(enable_timing=True)
    finished = torch.cuda.Event(enable_timing=True)
    started.record()
    with torch.inference_mode():
        output = model(pixel_values=batch).last_hidden_state
    finished.record()
    torch.cuda.synchronize(device)

    masks = np.frombuffer(example["mask"], dtype=np.uint8).reshape(33, 11, 64, 64)
    target_count = int(np.any(masks[TARGET_FRAME, 1:] != 0, axis=(-1, -2)).sum())
    return {
        "video_asset_id": hashlib.sha256(example["image"]).hexdigest(),
        "target_count": target_count,
        "input_frame_indices": list(INPUT_FRAME_INDICES),
        "input_tensor_shape": list(batch.shape),
        "token_shape": list(output.shape),
        "finite": bool(torch.isfinite(output).all().item()),
        "feature_sha256": hashlib.sha256(
            output.detach().float().cpu().contiguous().numpy().tobytes()
        ).hexdigest(),
        "forward_seconds_cuda_event": started.elapsed_time(finished) / 1000,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device),
    }


def _read_first_record(
    item: dict[str, str], *, processor: Any, model: Any, device: torch.device
) -> tuple[dict[str, Any], dict[str, Any]]:
    size = int(item["size"])
    if size > MAX_SHARD_BYTES:
        raise ValueError("selected pinned shard exceeds memory safety bound")
    url = (
        GCS_OBJECT_URL
        + urllib.parse.quote(item["name"], safe="")
        + "?alt=media&generation="
        + urllib.parse.quote(item["generation"], safe="")
    )
    request = urllib.request.Request(
        url, headers={"User-Agent": "tiny-omni-decision-cater-videofeature-smoke/1"}
    )
    compressed_md5 = hashlib.md5()
    compressed_sha = hashlib.sha256()
    response_bytes = 0
    decoder = zlib.decompressobj()
    buffer = bytearray()
    first_result: dict[str, Any] | None = None
    records_seen = 0
    with urllib.request.urlopen(request, timeout=90) as response:
        while True:
            chunk = response.read(READ_CHUNK_BYTES)
            if not chunk:
                break
            response_bytes += len(chunk)
            if response_bytes > size:
                raise ValueError("download exceeded pinned shard size")
            compressed_md5.update(chunk)
            compressed_sha.update(chunk)
            buffer.extend(decoder.decompress(chunk))
            records, consumed = _parse_tfrecord_buffer(buffer, verify_crc=True)
            for record in records:
                if records_seen == 0:
                    first_result = _forward_record(
                        record, processor=processor, model=model, device=device
                    )
                records_seen += 1
            if consumed:
                del buffer[:consumed]

    buffer.extend(decoder.flush())
    records, consumed = _parse_tfrecord_buffer(buffer, final=True, verify_crc=True)
    for record in records:
        if records_seen == 0:
            first_result = _forward_record(record, processor=processor, model=model, device=device)
        records_seen += 1
    if buffer[consumed:]:
        raise ValueError("unparsed TFRecord bytes remain")
    if not decoder.eof or response_bytes != size:
        raise ValueError("pinned shard stream is incomplete")
    actual_md5 = base64.b64encode(compressed_md5.digest()).decode("ascii")
    if actual_md5 != item["md5Hash"]:
        raise ValueError("pinned GCS MD5 mismatch")
    if first_result is None:
        raise ValueError("selected shard contained no records")
    return first_result, {
        "compressed_bytes": response_bytes,
        "compressed_md5_base64": actual_md5,
        "compressed_sha256": compressed_sha.hexdigest(),
        "records_and_tfrecord_crc32c_verified": records_seen,
        "generation": item["generation"],
        "pinned_size_bytes": size,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()
    inventory_bytes = args.inventory.read_bytes()
    inventory = json.loads(inventory_bytes)
    items = inventory["train_shards"]
    if not 0 <= args.shard_index < len(items):
        parser.error("shard index is outside the pinned TRAIN inventory")

    checkpoint_path = args.checkpoint_dir / "model.safetensors"
    checkpoint_sha = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    if checkpoint_sha != MODEL_SHA256:
        raise ValueError("DINOv2-small checkpoint hash mismatch")
    if not torch.cuda.is_available():
        raise RuntimeError("a CUDA device is required for this smoke")
    device = torch.device("cuda:0")
    processor = AutoImageProcessor.from_pretrained(args.checkpoint_dir, local_files_only=True)
    model = AutoModel.from_pretrained(args.checkpoint_dir, local_files_only=True).eval().to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if parameter_count != EXPECTED_PARAMETER_COUNT:
        raise ValueError(f"unexpected DINOv2-small parameter count: {parameter_count}")

    torch.cuda.reset_peak_memory_stats(device)
    features, stream = _read_first_record(
        items[args.shard_index], processor=processor, model=model, device=device
    )
    if not features["finite"] or features["token_shape"][0] != len(INPUT_FRAME_INDICES):
        raise ValueError("DINOv2 output shape or numerical checks failed")
    receipt = {
        "schema_version": 1,
        "status": "PASS_PINNED_CATER_DINOV2_TRAIN_FEATURE_SMOKE",
        "created_utc": datetime.now(UTC).isoformat(),
        "source_revision": SOURCE_REVISION,
        "source_inventory_sha256": hashlib.sha256(inventory_bytes).hexdigest(),
        "source_shard_index": args.shard_index,
        "stream": stream,
        "model_revision": MODEL_REVISION,
        "model_checkpoint_sha256": checkpoint_sha,
        "model_parameters": parameter_count,
        "model_device": str(device),
        "model_dtype": str(next(model.parameters()).dtype),
        "model_frozen": all(not parameter.requires_grad for parameter in model.parameters()),
        "cuda_device_name": torch.cuda.get_device_name(device),
        "model_python": __import__("sys").version,
        "torch_version": torch.__version__,
        "transformers_version": __import__("transformers").__version__,
        "pillow_version": PIL.__version__,
        "features": features,
        "raw_shard_persisted": False,
        "optimizer_or_training_run": False,
        "validation_or_test_payload_accessed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
