"""Build a frozen DINOv2-S feature cache for exact CATER frame-24 object counts."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import urllib.parse
import urllib.request
import zlib
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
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
EXPOSED_SUPPORT_SHARDS = frozenset({0, 50, 99})
EXPECTED_FULL_TRAIN_RECORDS = 39_364


def _split_for_video(video_asset_id: str, shard_index: int, seed: int) -> str:
    if shard_index in EXPOSED_SUPPORT_SHARDS:
        return "train"
    digest = hashlib.sha256(
        f"cater-count-frame24-v1:{seed}:{video_asset_id}".encode("ascii")
    ).digest()
    return "train" if int.from_bytes(digest[:8], "big") % 10 < 8 else "validation"


def _target_count(mask: bytes) -> int:
    masks = np.frombuffer(mask, dtype=np.uint8).reshape(33, 11, 64, 64)
    return int(np.any(masks[TARGET_FRAME, 1:] != 0, axis=(-1, -2)).sum())


def _save_split(
    output_dir: Path,
    name: str,
    features: list[np.ndarray],
    labels: list[int],
    ids: list[str],
) -> dict[str, Any]:
    feature_array = (
        np.concatenate(features, axis=0).astype(np.float16, copy=False)
        if features
        else np.empty((0, len(INPUT_FRAME_INDICES), 384), dtype=np.float16)
    )
    label_array = np.asarray(labels, dtype=np.int16)
    feature_path = output_dir / f"{name}-features.npy"
    label_path = output_dir / f"{name}-labels.npy"
    ids_path = output_dir / f"{name}-video-ids.txt"
    np.save(feature_path, feature_array, allow_pickle=False)
    np.save(label_path, label_array, allow_pickle=False)
    ids_path.write_text("\n".join(ids) + "\n", encoding="ascii")
    return {
        "examples": int(label_array.shape[0]),
        "feature_shape": list(feature_array.shape),
        "feature_dtype": str(feature_array.dtype),
        "labels": {str(key): value for key, value in sorted(Counter(labels).items())},
        "video_ids_sha256": hashlib.sha256(ids_path.read_bytes()).hexdigest(),
        "features_sha256": hashlib.sha256(feature_path.read_bytes()).hexdigest(),
        "labels_sha256": hashlib.sha256(label_path.read_bytes()).hexdigest(),
        "feature_bytes": feature_path.stat().st_size,
        "label_bytes": label_path.stat().st_size,
    }


def extract_shard(
    item: dict[str, str],
    *,
    shard_index: int,
    processor: Any,
    model: Any,
    device: torch.device,
    batch_videos: int,
    all_video_ids: set[str],
    split_rows: dict[str, dict[str, list[Any]]],
) -> dict[str, Any]:
    size = int(item["size"])
    if size > MAX_SHARD_BYTES:
        raise ValueError("pinned shard exceeds bounded in-memory access limit")
    url = (
        GCS_OBJECT_URL
        + urllib.parse.quote(item["name"], safe="")
        + "?alt=media&generation="
        + urllib.parse.quote(item["generation"], safe="")
    )
    request = urllib.request.Request(
        url, headers={"User-Agent": "tiny-omni-decision-cater-count-features/1"}
    )
    response_md5 = hashlib.md5()
    response_sha = hashlib.sha256()
    response_bytes = 0
    decoder = zlib.decompressobj()
    buffer = bytearray()
    records_seen = 0
    pending_images: list[Image.Image] = []
    pending_rows: list[tuple[str, int, str]] = []
    features_by_split: dict[str, list[np.ndarray]] = {"train": [], "validation": []}
    labels_by_split: dict[str, list[int]] = {"train": [], "validation": []}
    ids_by_split: dict[str, list[str]] = {"train": [], "validation": []}

    def flush_batch() -> None:
        if not pending_rows:
            return
        pixel_values = processor(images=pending_images, return_tensors="pt")[
            "pixel_values"
        ].to(device)
        with torch.inference_mode():
            output = model(pixel_values=pixel_values).last_hidden_state[:, 0, :]
        if not bool(torch.isfinite(output).all().item()):
            raise ValueError("non-finite DINOv2 features")
        output_rows = output.float().cpu().numpy().astype(np.float16).reshape(
            len(pending_rows), len(INPUT_FRAME_INDICES), -1
        )
        for index, (split, target, video_asset_id) in enumerate(pending_rows):
            features_by_split[split].append(output_rows[index : index + 1])
            labels_by_split[split].append(target)
            ids_by_split[split].append(video_asset_id)
        del pending_images[:]
        del pending_rows[:]

    def consume(record: bytes) -> None:
        nonlocal records_seen
        example = parse_example(record)
        video_asset_id = hashlib.sha256(example["image"]).hexdigest()
        if video_asset_id in all_video_ids:
            raise ValueError("duplicate exact video asset hash in pinned TRAIN source")
        all_video_ids.add(video_asset_id)
        split = _split_for_video(video_asset_id, shard_index, 17)
        target = _target_count(example["mask"])
        if target < 0 or target > 10:
            raise ValueError("foreground object count outside mask-channel range")
        frames = np.frombuffer(example["image"], dtype=np.uint8).reshape(33, 64, 64, 3)
        pending_images.extend(Image.fromarray(frames[index]) for index in INPUT_FRAME_INDICES)
        pending_rows.append((split, target, video_asset_id))
        records_seen += 1
        if len(pending_rows) == batch_videos:
            flush_batch()

    with urllib.request.urlopen(request, timeout=90) as response:
        while True:
            chunk = response.read(READ_CHUNK_BYTES)
            if not chunk:
                break
            response_bytes += len(chunk)
            if response_bytes > size:
                raise ValueError("download exceeded pinned shard size")
            response_md5.update(chunk)
            response_sha.update(chunk)
            buffer.extend(decoder.decompress(chunk))
            records, consumed = _parse_tfrecord_buffer(buffer, verify_crc=True)
            for record in records:
                consume(record)
            if consumed:
                del buffer[:consumed]
    buffer.extend(decoder.flush())
    records, consumed = _parse_tfrecord_buffer(buffer, final=True, verify_crc=True)
    for record in records:
        consume(record)
    flush_batch()
    if buffer[consumed:]:
        raise ValueError("unparsed TFRecord bytes remain")
    if not decoder.eof or response_bytes != size:
        raise ValueError("pinned shard stream is incomplete")
    actual_md5 = base64.b64encode(response_md5.digest()).decode("ascii")
    if actual_md5 != item["md5Hash"]:
        raise ValueError("pinned GCS MD5 mismatch")

    for split in ("train", "validation"):
        split_rows[split]["features"].extend(features_by_split[split])
        split_rows[split]["labels"].extend(labels_by_split[split])
        split_rows[split]["ids"].extend(ids_by_split[split])
    # Video IDs are recorded in the same order as the batch feature rows.
    # Recover them from the record hashes kept below in split_rows.
    return {
        "shard_index": shard_index,
        "generation": item["generation"],
        "compressed_bytes": response_bytes,
        "compressed_md5_base64": actual_md5,
        "compressed_sha256": response_sha.hexdigest(),
        "records": records_seen,
        "tfrecord_crc32c_verified": True,
        "selected_video_ids_exposed_before_fit": shard_index in EXPOSED_SUPPORT_SHARDS,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--shard-indexes", nargs="+", type=int, default=list(range(100)))
    parser.add_argument("--batch-videos", type=int, default=4)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.seed != 17:
        parser.error("the predeclared CATER split seed is fixed at 17")
    if args.batch_videos < 1 or args.batch_videos > 8:
        parser.error("batch-videos must be between 1 and 8")
    indexes = sorted(set(args.shard_indexes))
    if len(indexes) != len(args.shard_indexes):
        parser.error("duplicate shard indexes are not allowed")
    inventory_bytes = args.inventory.read_bytes()
    inventory = json.loads(inventory_bytes)
    items = inventory["train_shards"]
    if any(index < 0 or index >= len(items) for index in indexes):
        parser.error("every index must refer to an inventory TRAIN shard")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("output directory must be new or empty; artifacts are never overwritten")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = args.checkpoint_dir / "model.safetensors"
    checkpoint_sha = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    if checkpoint_sha != MODEL_SHA256:
        raise ValueError("DINOv2-small checkpoint hash mismatch")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the admitted local Path A extractor")
    device = torch.device("cuda:0")
    processor = AutoImageProcessor.from_pretrained(args.checkpoint_dir, local_files_only=True)
    model = AutoModel.from_pretrained(args.checkpoint_dir, local_files_only=True).eval().to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if parameter_count != EXPECTED_PARAMETER_COUNT:
        raise ValueError(f"unexpected DINOv2-small parameter count: {parameter_count}")

    split_rows = {
        split: {"features": [], "labels": [], "ids": []}
        for split in ("train", "validation")
    }
    all_video_ids: set[str] = set()
    shard_results = []
    for completed, index in enumerate(indexes, start=1):
        result = extract_shard(
            items[index],
            shard_index=index,
            processor=processor,
            model=model,
            device=device,
            batch_videos=args.batch_videos,
            all_video_ids=all_video_ids,
            split_rows=split_rows,
        )
        shard_results.append(result)
        print(f"Extracted pinned TRAIN shard {index} ({completed}/{len(indexes)})", flush=True)
    records = sum(result["records"] for result in shard_results)
    if indexes == list(range(100)) and records != EXPECTED_FULL_TRAIN_RECORDS:
        raise ValueError(
            f"expected {EXPECTED_FULL_TRAIN_RECORDS} full TRAIN records, received {records}"
        )
    if len(all_video_ids) != records:
        raise ValueError("video asset group count differs from extracted record count")
    if set(split_rows["train"]["ids"]) & set(split_rows["validation"]["ids"]):
        raise ValueError("exact video asset hash overlaps train and validation")

    split_receipts = {
        split: _save_split(
            args.output_dir,
            split,
            split_rows[split]["features"],
            split_rows[split]["labels"],
            split_rows[split]["ids"],
        )
        for split in ("train", "validation")
    }
    metadata = {
        "schema_version": 1,
        "status": "PASS_FROZEN_FEATURE_CACHE_CREATED",
        "created_utc": datetime.now(UTC).isoformat(),
        "experiment_id": "cater-count-frame24-dinov2-small-v1",
        "source_revision": SOURCE_REVISION,
        "source_inventory_sha256": hashlib.sha256(inventory_bytes).hexdigest(),
        "source_shard_indexes": indexes,
        "source_records": records,
        "source_unique_video_hashes": len(all_video_ids),
        "cross_split_video_hash_overlap": 0,
        "split": {
            "policy": (
                "shards 0/50/99 are forced to train because their target support was inspected; "
                "other records use SHA256('cater-count-frame24-v1:17:' + exact video SHA256) "
                "modulo 10, 0-7 train / 8-9 validation"
            ),
            "seed": 17,
            "exposed_support_shards_train_only": sorted(EXPOSED_SUPPORT_SHARDS),
        },
        "task": {
            "question_template": (
                "How many distinct foreground objects are visible at video frame 24?"
            ),
            "options": (
                "sorted observed integer counts from foreground masks 1-10; no examples are removed"
            ),
            "target_frame": TARGET_FRAME,
            "input_frame_indices": list(INPUT_FRAME_INDICES),
            "target_source": (
                "CATER ground-truth segmentation mask channels 1-10; background channel 0 excluded"
            ),
            "one_example_per_video": True,
        },
        "encoder": {
            "revision": MODEL_REVISION,
            "checkpoint_sha256": checkpoint_sha,
            "parameters": parameter_count,
            "device": str(device),
            "dtype": str(next(model.parameters()).dtype),
            "frozen": all(not parameter.requires_grad for parameter in model.parameters()),
            "feature": "per-frame DINOv2 CLS token, eight ordered features, float16 cache",
            "processor": json.loads(
                (args.checkpoint_dir / "preprocessor_config.json").read_text(encoding="utf-8")
            ),
        },
        "runtime": {
            "python": __import__("sys").version,
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "cuda_device": torch.cuda.get_device_name(device),
            "batch_videos": args.batch_videos,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device),
        },
        "splits": split_receipts,
        "shards": shard_results,
        "raw_data_persisted": False,
        "optimizer_or_training_started": False,
        "official_test_payload_accessed": False,
        "sealed_audit_loaded": False,
        "all_corpus_video_ids_sha256": hashlib.sha256(
            "\n".join(sorted(all_video_ids)).encode("ascii")
        ).hexdigest(),
    }
    metadata_path = args.output_dir / "run-metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    hashes = {"run_metadata_sha256": hashlib.sha256(metadata_path.read_bytes()).hexdigest()}
    (args.output_dir / "artifact-hashes.json").write_text(
        json.dumps(hashes, indent=2) + "\n", encoding="utf-8"
    )
    metadata["run_metadata_sha256"] = hashes["run_metadata_sha256"]
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
