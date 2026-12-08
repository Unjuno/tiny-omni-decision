"""Extract mask-aligned CATER XYZ targets without persisting media or using GPU."""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import json
import urllib.parse
import urllib.request
import zlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from scripts.pretrained_reuse.audit_cater_mask_tfrecord import (
    GCS_OBJECT_URL,
    MAX_SHARD_BYTES,
    READ_CHUNK_BYTES,
    _parse_tfrecord_buffer,
    parse_example,
)
from tiny_omni_decision.cater_count_change import visible_positions_for_frame

SOURCE_REVISION = (
    "google-deepmind/multi_object_datasets@"
    "a32c3bcbb4c75cb7243894d45fb6f226cd906f65"
)
SPLIT_SEED = 17
FORCED_TRAIN_SHARDS = frozenset({0, 50, 99})
TARGET_FRAME = 24
EXPECTED_RECORDS = 39_364


def _split(video_asset_id: str, shard_index: int) -> str:
    if shard_index in FORCED_TRAIN_SHARDS:
        return "train"
    digest = hashlib.sha256(
        f"cater-count-frame24-v1:{SPLIT_SEED}:{video_asset_id}".encode("ascii")
    ).digest()
    return "train" if int.from_bytes(digest[:8], "big") % 10 < 8 else "validation"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _ordered_ids_match(ids: list[str], reference_bytes: bytes) -> bool:
    """Compare ID order independently of the host platform's newline encoding."""
    try:
        reference_ids = [line.decode("ascii") for line in reference_bytes.splitlines()]
    except UnicodeDecodeError:
        return False
    return ids == reference_ids


def _coordinate_stats(values: np.ndarray, visible: np.ndarray) -> dict[str, list[float]]:
    selected = values[visible].astype(np.float64)
    if selected.size == 0 or not np.isfinite(selected).all():
        raise ValueError("no finite visible coordinate targets")
    return {
        "mean": selected.mean(axis=0).tolist(),
        "std": selected.std(axis=0).tolist(),
        "min": selected.min(axis=0).tolist(),
        "p01": np.quantile(selected, 0.01, axis=0).tolist(),
        "median": np.quantile(selected, 0.5, axis=0).tolist(),
        "p99": np.quantile(selected, 0.99, axis=0).tolist(),
        "max": selected.max(axis=0).tolist(),
    }


def verify_shard_matches_crc_verified_reference(
    current: dict[str, Any], prior: dict[str, Any]
) -> None:
    if prior.get("tfrecord_crc32c_verified") is not True:
        raise ValueError("reference shard lacks a successful TFRecord CRC32C check")
    for field in (
        "generation",
        "compressed_bytes",
        "compressed_md5_base64",
        "compressed_sha256",
        "records",
    ):
        if current[field] != prior[field]:
            raise ValueError(f"{field} differs from the prior CRC-verified shard")


def extract_shard(
    item: dict[str, str],
    *,
    shard_index: int,
    all_video_ids: set[str],
    split_rows: dict[str, dict[str, list[Any]]],
) -> tuple[dict[str, Any], dict[str, dict[str, list[Any]]], list[str]]:
    size = int(item["size"])
    if size > MAX_SHARD_BYTES:
        raise ValueError("pinned shard exceeds bounded access limit")
    url = (
        GCS_OBJECT_URL
        + urllib.parse.quote(item["name"], safe="")
        + "?alt=media&generation="
        + urllib.parse.quote(item["generation"], safe="")
    )
    request = urllib.request.Request(
        url, headers={"User-Agent": "tiny-omni-decision-cater-position-targets/1"}
    )
    response_md5 = hashlib.md5()
    response_sha = hashlib.sha256()
    response_bytes = 0
    decoder = zlib.decompressobj()
    buffer = bytearray()
    ids_in_order: list[str] = []
    split_counts = {"train": 0, "validation": 0}
    visible_slots = 0
    visible_nonfinite = 0
    shard_rows = {
        split: {"positions": [], "visibility": [], "labels": [], "ids": []}
        for split in split_counts
    }

    def consume(record: bytes) -> None:
        nonlocal visible_slots, visible_nonfinite
        example = parse_example(record)
        video_id = hashlib.sha256(example["image"]).hexdigest()
        if video_id in all_video_ids:
            raise ValueError("duplicate exact video asset hash in pinned TRAIN source")
        all_video_ids.add(video_id)
        split = _split(video_id, shard_index)
        positions, visibility = visible_positions_for_frame(
            example["mask"], example["object_positions"], frame=TARGET_FRAME
        )
        visible_slots += int(visibility.sum())
        # visible_positions_for_frame fails closed on non-finite visible slots.
        target_count = int(visibility.sum())
        shard_rows[split]["positions"].append(positions)
        shard_rows[split]["visibility"].append(visibility)
        shard_rows[split]["labels"].append(target_count)
        shard_rows[split]["ids"].append(video_id)
        split_counts[split] += 1
        ids_in_order.append(video_id)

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
            records, consumed = _parse_tfrecord_buffer(buffer, verify_crc=False)
            for record in records:
                consume(record)
            if consumed:
                del buffer[:consumed]
    buffer.extend(decoder.flush())
    records, consumed = _parse_tfrecord_buffer(buffer, final=True, verify_crc=False)
    for record in records:
        consume(record)
    if buffer[consumed:]:
        raise ValueError("unparsed TFRecord bytes remain")
    if not decoder.eof or response_bytes != size:
        raise ValueError("pinned zlib stream or object size is incomplete")
    actual_md5 = base64.b64encode(response_md5.digest()).decode("ascii")
    if actual_md5 != item["md5Hash"]:
        raise ValueError("pinned GCS MD5 mismatch")
    for split in split_counts:
        for key in shard_rows[split]:
            split_rows[split][key].extend(shard_rows[split][key])
    result = {
        "shard_index": shard_index,
        "generation": item["generation"],
        "compressed_bytes": response_bytes,
        "compressed_md5_base64": actual_md5,
        "compressed_sha256": response_sha.hexdigest(),
        "records": len(ids_in_order),
        "split_counts": split_counts,
        "visible_position_targets": visible_slots,
        "visible_nonfinite_position_targets": visible_nonfinite,
        "tfrecord_crc32c_rechecked": False,
        "ordered_video_ids_sha256": hashlib.sha256(
            "\n".join(ids_in_order).encode("ascii")
        ).hexdigest(),
    }
    return result, split_rows, ids_in_order


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--reference-cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--attempt-id", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--shard-indexes", nargs="+", type=int, default=list(range(100)))
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("output directory must be new or empty; artifacts are never overwritten")
    reference_metadata_path = args.reference_cache_dir / "run-metadata.json"
    reference_metadata = json.loads(reference_metadata_path.read_text(encoding="utf-8"))
    if reference_metadata["source_revision"] != SOURCE_REVISION:
        parser.error("reference feature cache has a different source revision")
    inventory_bytes = args.inventory.read_bytes()
    inventory = json.loads(inventory_bytes)
    if inventory["source_revision"] != SOURCE_REVISION:
        parser.error("inventory source revision differs from pinned source")
    inventory_sha256 = hashlib.sha256(inventory_bytes).hexdigest()
    if inventory_sha256 != reference_metadata["source_inventory_sha256"]:
        parser.error("feature cache was not extracted from this exact shard inventory")
    reference_shards = {shard["shard_index"]: shard for shard in reference_metadata["shards"]}
    if set(reference_shards) != set(range(100)) or not all(
        shard.get("tfrecord_crc32c_verified") is True
        for shard in reference_shards.values()
    ):
        parser.error("reference feature cache lacks full TRAIN TFRecord CRC verification")
    shard_indexes = sorted(set(args.shard_indexes))
    if len(shard_indexes) != len(args.shard_indexes):
        parser.error("duplicate TRAIN shard indexes are not allowed")
    if shard_indexes != list(range(100)):
        parser.error("full target cache requires all 100 pinned TRAIN shards")
    if args.workers < 1 or args.workers > 8:
        parser.error("workers must be between 1 and 8")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    split_rows = {
        split: {"positions": [], "visibility": [], "labels": [], "ids": []}
        for split in ("train", "validation")
    }
    completed: dict[
        int, tuple[dict[str, Any], dict[str, dict[str, list[Any]]], list[str]]
    ] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                extract_shard,
                inventory["train_shards"][index],
                shard_index=index,
                all_video_ids=set(),
                split_rows={
                    split: {
                        "positions": [],
                        "visibility": [],
                        "labels": [],
                        "ids": [],
                    }
                    for split in ("train", "validation")
                },
            ): index
            for index in shard_indexes
        }
        for future in concurrent.futures.as_completed(futures):
            index = futures[future]
            completed[index] = future.result()
            print(f"Extracted position targets from pinned TRAIN shard {index}", flush=True)

    all_video_ids: set[str] = set()
    shard_results = []
    for index in shard_indexes:
        shard_result, shard_rows, shard_video_ids = completed[index]
        if len(set(shard_video_ids)) != len(shard_video_ids):
            raise ValueError(f"duplicate exact video hash within shard {index}")
        if all_video_ids.intersection(shard_video_ids):
            raise ValueError("duplicate exact video hash across pinned TRAIN shards")
        prior = reference_shards[index]
        verify_shard_matches_crc_verified_reference(shard_result, prior)
        shard_result["matches_prior_crc_verified_shard_bytes"] = True
        all_video_ids.update(shard_video_ids)
        shard_results.append(shard_result)
        for split in ("train", "validation"):
            for key in split_rows[split]:
                split_rows[split][key].extend(shard_rows[split][key])

    result_splits = {}
    for split, rows in split_rows.items():
        positions = np.asarray(rows["positions"], dtype=np.float32)
        visibility = np.asarray(rows["visibility"], dtype=np.bool_)
        labels = np.asarray(rows["labels"], dtype=np.int16)
        ids_bytes = ("\n".join(rows["ids"]) + "\n").encode("ascii")
        expected = reference_metadata["splits"][split]
        reference_ids = (args.reference_cache_dir / f"{split}-video-ids.txt").read_bytes()
        reference_labels = np.load(
            args.reference_cache_dir / f"{split}-labels.npy", allow_pickle=False
        )
        if not _ordered_ids_match(rows["ids"], reference_ids):
            raise ValueError(f"{split} target sample ID order differs from feature cache")
        # Preserve the existing cache's exact ID-file bytes and hash (including
        # its Windows CRLF convention) once the semantic row order matches.
        ids_bytes = reference_ids
        if not np.array_equal(labels, reference_labels):
            raise ValueError(f"{split} frame-24 count labels differ from feature cache")
        if len(rows["ids"]) != expected["examples"]:
            raise ValueError(f"{split} target count differs from reference cache")

        positions_path = args.output_dir / f"{split}-frame24-xyz.npy"
        visibility_path = args.output_dir / f"{split}-frame24-visible.npy"
        ids_path = args.output_dir / f"{split}-video-ids.txt"
        np.save(positions_path, positions, allow_pickle=False)
        np.save(visibility_path, visibility, allow_pickle=False)
        ids_path.write_bytes(ids_bytes)
        result_splits[split] = {
            "examples": len(rows["ids"]),
            "unique_video_hashes": len(set(rows["ids"])),
            "positions_shape": list(positions.shape),
            "positions_dtype": str(positions.dtype),
            "visibility_shape": list(visibility.shape),
            "visible_slots": int(visibility.sum()),
            "visible_nonfinite_slots": 0,
            "frame24_count_labels_match_reference": True,
            "ids_exact_order_match_reference": True,
            "video_ids_sha256": hashlib.sha256(ids_bytes).hexdigest(),
            "position_stats_visible_slots": _coordinate_stats(positions, visibility),
            "positions_sha256": _sha256(positions_path),
            "visibility_sha256": _sha256(visibility_path),
            "ids_file_sha256": _sha256(ids_path),
            "target_bytes": positions_path.stat().st_size + visibility_path.stat().st_size,
        }

    if len(all_video_ids) != EXPECTED_RECORDS:
        raise ValueError(f"expected {EXPECTED_RECORDS} unique videos, found {len(all_video_ids)}")
    train_ids = set(split_rows["train"]["ids"])
    validation_ids = set(split_rows["validation"]["ids"])
    if train_ids & validation_ids:
        raise ValueError("train/validation exact video hash overlap")
    metadata = {
        "schema_version": 1,
        "id": args.attempt_id,
        "status": "PASS_TARGET_CACHE_ALIGNED_TO_FROZEN_FEATURE_IDS",
        "created_utc": datetime.now(UTC).isoformat(),
        "source_revision": SOURCE_REVISION,
        "source_inventory_sha256": hashlib.sha256(inventory_bytes).hexdigest(),
        "source_records": sum(shard["records"] for shard in shard_results),
        "source_unique_video_hashes": len(all_video_ids),
        "source_compressed_bytes": sum(shard["compressed_bytes"] for shard in shard_results),
        "shards": shard_results,
        "workers": args.workers,
        "tfrecord_crc32c_policy": (
            "not recomputed during this target-only reread; each exact compressed "
            "byte stream is pinned by generation/size/MD5/SHA and must match the "
            "same reference extraction shard that passed TFRecord CRC32C"
        ),
        "split": reference_metadata["split"],
        "target": {
            "frame": TARGET_FRAME,
            "positions": "CATER object_positions rows 0-9, XYZ at frame 24",
            "visibility": "any nonzero mask pixel in foreground mask channels 1-10 at frame 24",
            "mask_channel_to_position_row": "position row = mask channel - 1",
            "invisible_slots": "position target zero-filled and excluded by visibility mask",
            "visible_nonfinite": "fatal error",
        },
        "reference_feature_cache": {
            "path": str(args.reference_cache_dir),
            "metadata_sha256": _sha256(reference_metadata_path),
            "cache_id_order_and_count_label_parity": "exact",
        },
        "splits": result_splits,
        "cross_split_exact_video_hash_overlap": len(train_ids & validation_ids),
        "raw_media_persisted": False,
        "gpu_used": False,
        "official_test_payload_accessed": False,
        "sealed_audit_loaded": False,
    }
    metadata_path = args.output_dir / "position-target-metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    hashes = {
        path.name: _sha256(path)
        for path in sorted(args.output_dir.iterdir())
        if path.is_file() and path != args.output_dir / "artifact-hashes.json"
    }
    (args.output_dir / "artifact-hashes.json").write_text(
        json.dumps(hashes, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
