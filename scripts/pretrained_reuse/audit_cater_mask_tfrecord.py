"""Bounded, in-memory audit of pinned CATER-with-masks TFRecord shards."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import struct
import sys
import urllib.parse
import urllib.request
import zlib
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

GCS_OBJECT_URL = "https://storage.googleapis.com/storage/v1/b/multi-object-datasets/o/"
READ_CHUNK_BYTES = 1024 * 1024
MAX_RECORD_BYTES = 8 * 1024 * 1024
MAX_SHARD_BYTES = 100 * 1024 * 1024
SEQUENCE_LENGTH = 33
IMAGE_BYTES = SEQUENCE_LENGTH * 64 * 64 * 3
MASK_BYTES = SEQUENCE_LENGTH * 11 * 64 * 64
CAMERA_FLOATS = SEQUENCE_LENGTH * 4 * 4
POSITION_FLOATS = 11 * SEQUENCE_LENGTH * 3
BACKGROUND_MASK_SLOT = 0


def _read_varint(payload: bytes, offset: int) -> tuple[int, int]:
    value = 0
    shift = 0
    while offset < len(payload) and shift < 70:
        byte = payload[offset]
        offset += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, offset
        shift += 7
    raise ValueError("malformed protobuf varint")


def protobuf_fields(payload: bytes) -> Iterator[tuple[int, int, int | bytes]]:
    """Yield protobuf fields without generated TensorFlow message classes."""
    offset = 0
    while offset < len(payload):
        tag, offset = _read_varint(payload, offset)
        field_number, wire_type = tag >> 3, tag & 7
        if field_number == 0:
            raise ValueError("protobuf field number zero is invalid")
        if wire_type == 0:
            value, offset = _read_varint(payload, offset)
        elif wire_type == 1:
            if offset + 8 > len(payload):
                raise ValueError("truncated fixed64 protobuf field")
            value = payload[offset : offset + 8]
            offset += 8
        elif wire_type == 2:
            length, offset = _read_varint(payload, offset)
            if offset + length > len(payload):
                raise ValueError("truncated length-delimited protobuf field")
            value = payload[offset : offset + length]
            offset += length
        elif wire_type == 5:
            if offset + 4 > len(payload):
                raise ValueError("truncated fixed32 protobuf field")
            value = payload[offset : offset + 4]
            offset += 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire_type}")
        yield field_number, wire_type, value


def _crc32c_table() -> tuple[int, ...]:
    table = []
    for initial in range(256):
        crc = initial
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82F63B78 if crc & 1 else 0)
        table.append(crc)
    return tuple(table)


CRC32C_TABLE = _crc32c_table()


def crc32c(payload: bytes) -> int:
    crc = 0xFFFFFFFF
    for byte in payload:
        crc = CRC32C_TABLE[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def masked_crc32c(payload: bytes) -> int:
    crc = crc32c(payload)
    return (((crc >> 15) | (crc << 17)) + 0xA282EAD8) & 0xFFFFFFFF


def _bytes_list(feature: bytes) -> list[bytes]:
    values = []
    for field, wire, nested in protobuf_fields(feature):
        if field == 1 and wire == 2:
            values.extend(
                value
                for value_field, value_wire, value in protobuf_fields(nested)
                if value_field == 1 and value_wire == 2
            )
    return values


def _float_list(feature: bytes) -> list[float]:
    values: list[float] = []
    for field, wire, nested in protobuf_fields(feature):
        if field == 2 and wire == 2:
            for packed_field, packed_wire, packed in protobuf_fields(nested):
                if packed_field == 1 and packed_wire == 2:
                    if len(packed) % 4:
                        raise ValueError("packed float list has invalid byte length")
                    values.extend(value[0] for value in struct.iter_unpack("<f", packed))
    return values


def parse_example(payload: bytes) -> dict[str, Any]:
    features_payload = next(
        (
            value
            for field, wire, value in protobuf_fields(payload)
            if field == 1 and wire == 2
        ),
        None,
    )
    if features_payload is None:
        raise ValueError("tf.train.Example has no Features message")

    parsed: dict[str, Any] = {}
    required = {"image", "mask", "camera_matrix", "object_positions"}
    for field, wire, entry in protobuf_fields(features_payload):
        if field != 1 or wire != 2:
            continue
        key = None
        feature = None
        for entry_field, entry_wire, entry_value in protobuf_fields(entry):
            if entry_field == 1 and entry_wire == 2:
                key = entry_value.decode("utf-8")
            elif entry_field == 2 and entry_wire == 2:
                feature = entry_value
        if key not in required or feature is None:
            continue
        if key in {"image", "mask"}:
            byte_values = _bytes_list(feature)
            if len(byte_values) != 1:
                raise ValueError(f"expected one bytes-list value for {key}")
            parsed[key] = byte_values[0]
        else:
            parsed[key] = _float_list(feature)

    if set(parsed) != required:
        raise ValueError(f"required feature keys missing: {sorted(required - set(parsed))}")
    if len(parsed["image"]) != IMAGE_BYTES:
        raise ValueError("unexpected image byte count")
    if len(parsed["mask"]) != MASK_BYTES:
        raise ValueError("unexpected mask byte count")
    if len(parsed["camera_matrix"]) != CAMERA_FLOATS:
        raise ValueError("unexpected camera_matrix float count")
    if len(parsed["object_positions"]) != POSITION_FLOATS:
        raise ValueError("unexpected object_positions float count")
    if not all(math.isfinite(value) for value in parsed["camera_matrix"]):
        raise ValueError("non-finite camera_matrix value")
    parsed["non_finite_position_values"] = sum(
        not math.isfinite(value) for value in parsed["object_positions"]
    )
    return parsed


def _parse_tfrecord_buffer(
    buffer: bytearray, *, final: bool = False, verify_crc: bool = True
) -> tuple[list[bytes], int]:
    records: list[bytes] = []
    offset = 0
    while len(buffer) - offset >= 12:
        length_bytes = bytes(buffer[offset : offset + 8])
        length = struct.unpack("<Q", length_bytes)[0]
        if length > MAX_RECORD_BYTES:
            raise ValueError("TFRecord exceeds the bounded record size")
        total_length = 16 + length
        if len(buffer) - offset < total_length:
            break
        stored_length_crc = struct.unpack_from("<I", buffer, offset + 8)[0]
        if verify_crc and stored_length_crc != masked_crc32c(length_bytes):
            raise ValueError("TFRecord length CRC32C mismatch")
        payload_start = offset + 12
        payload_end = payload_start + length
        record = bytes(buffer[payload_start:payload_end])
        stored_payload_crc = struct.unpack_from("<I", buffer, payload_end)[0]
        if verify_crc and stored_payload_crc != masked_crc32c(record):
            raise ValueError("TFRecord payload CRC32C mismatch")
        records.append(record)
        offset += total_length
    if final and offset != len(buffer):
        raise ValueError("trailing bytes after final TFRecord")
    return records, offset


def _audit_record(
    record: bytes,
) -> tuple[
    dict[str, int],
    dict[str, str],
    int,
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
]:
    example = parse_example(record)
    position_mask_stats = count_position_mask_consistency(
        example["mask"], example["object_positions"]
    )
    temporal_mask_stats = audit_temporal_mask_support(example["mask"])
    camera_stats = audit_camera_temporal_support(example["camera_matrix"])
    # The initial rendered state is a grouping heuristic, not a publisher scene
    # ID. Do not include camera or position features: camera variants and
    # malformed position slots must not split an otherwise identical image.
    initial_state = hashlib.sha256()
    initial_state.update(example["image"][: 64 * 64 * 3])
    initial_state.update(example["mask"][: 11 * 64 * 64])
    identities = {
        "sample_id": hashlib.sha256(record).hexdigest(),
        "initial_state_group_id": initial_state.hexdigest(),
        "video_asset_id": hashlib.sha256(example["image"]).hexdigest(),
    }
    return (
        {
        "image_bytes": len(example["image"]),
        "mask_bytes": len(example["mask"]),
        "camera_floats": len(example["camera_matrix"]),
        "position_floats": len(example["object_positions"]),
        },
        identities,
        example["non_finite_position_values"],
        position_mask_stats,
        temporal_mask_stats,
        camera_stats,
    )


def make_grouped_splits(
    records: list[dict[str, str]], *, seed: int = 17
) -> dict[str, Any]:
    """Assign complete initial-state groups to deterministic 80/10/10 folds."""
    seen_ids: set[str] = set()
    duplicate_sample_id_rows = 0
    group_to_split: dict[str, str] = {}
    split_records: dict[str, list[dict[str, str]]] = {
        "train": [],
        "validation": [],
        "reserved_train_holdout": [],
    }
    for record in records:
        sample_id = record["sample_id"]
        group_id = record["initial_state_group_id"]
        if sample_id in seen_ids:
            duplicate_sample_id_rows += 1
        seen_ids.add(sample_id)
        split = group_to_split.get(group_id)
        if split is None:
            key = hashlib.sha256(f"cater-split-v1:{seed}:{group_id}".encode()).digest()
            bucket = int.from_bytes(key[:8], "big") % 10
            split = (
                "train"
                if bucket < 8
                else "validation"
                if bucket == 8
                else "reserved_train_holdout"
            )
            group_to_split[group_id] = split
        split_records[split].append(record)

    split_groups = {
        split: {record["initial_state_group_id"] for record in items}
        for split, items in split_records.items()
    }
    split_media = {
        split: {record["video_asset_id"] for record in items}
        for split, items in split_records.items()
    }
    split_ids = {
        split: [record["sample_id"] for record in items]
        for split, items in split_records.items()
    }
    split_pairs = (
        ("train", "validation"),
        ("train", "reserved_train_holdout"),
        ("validation", "reserved_train_holdout"),
    )
    for left, right in split_pairs:
        if split_groups[left] & split_groups[right]:
            raise ValueError(f"initial-state groups overlap: {left}/{right}")
        if split_media[left] & split_media[right]:
            raise ValueError(f"video asset IDs overlap: {left}/{right}")
    return {
        "algorithm": (
            "SHA256('cater-split-v1:{seed}:' + initial_state_group_id) mod 10; "
            "0-7 train, 8 validation, 9 reserved_train_holdout"
        ),
        "seed": seed,
        "exact_duplicate_sample_id_rows": duplicate_sample_id_rows,
        "counts": {
            split: {
                "examples": len(items),
                "unique_initial_state_groups": len(split_groups[split]),
                "unique_video_assets": len(split_media[split]),
                "ordered_sample_ids_sha256": hashlib.sha256(
                    "\n".join(split_ids[split]).encode()
                ).hexdigest(),
            }
            for split, items in split_records.items()
        },
        "cross_split_initial_state_group_overlap": 0,
        "cross_split_exact_video_asset_overlap": 0,
        "ordered_records": [
            {**record, "split": split}
            for split, items in split_records.items()
            for record in items
        ],
    }


def count_position_mask_consistency(mask: bytes, positions: list[float]) -> dict[str, Any]:
    """Compare foreground masks 1-10 with object position slots 0-9.

    CATER mask channel zero is background, while object_positions contains
    object rows only. Therefore foreground mask slot ``m`` aligns to position
    slot ``m - 1``; position slot 10 is padding.
    """
    if len(mask) != MASK_BYTES or len(positions) != POSITION_FLOATS:
        raise ValueError("unexpected mask or object_positions size")
    by_entity = {
        str(mask_slot): {
            "aligned_position_slot": mask_slot - 1,
            "visible_entity_frame_slots": 0,
            "non_finite_position_entity_frame_slots": 0,
            "visible_slots_with_non_finite_positions": 0,
        }
        for mask_slot in range(1, 11)
    }
    for mask_slot in range(1, 11):
        position_slot = mask_slot - 1
        for timestep in range(SEQUENCE_LENGTH):
            mask_start = (timestep * 11 + mask_slot) * 64 * 64
            mask_end = mask_start + 64 * 64
            visible = mask.count(0, mask_start, mask_end) != 64 * 64
            position_start = position_slot * SEQUENCE_LENGTH * 3 + timestep * 3
            position = positions[position_start : position_start + 3]
            invalid = not all(math.isfinite(value) for value in position)
            stats = by_entity[str(mask_slot)]
            stats["visible_entity_frame_slots"] += int(visible)
            stats["non_finite_position_entity_frame_slots"] += int(invalid)
            stats["visible_slots_with_non_finite_positions"] += int(visible and invalid)
    totals = {
        key: sum(stats[key] for stats in by_entity.values())
        for key in next(iter(by_entity.values()))
    }
    return {
        "mask_to_position_slot_offset": -1,
        "background_mask_slot": BACKGROUND_MASK_SLOT,
        "unused_position_padding_slot": 10,
        "totals": totals,
        "by_entity_slot": by_entity,
    }


def audit_temporal_mask_support(mask: bytes) -> dict[str, Any]:
    """Summarize endpoint mask-slot persistence and pixel coverage."""
    if len(mask) != MASK_BYTES:
        raise ValueError("unexpected mask size")
    mask_frames = np.frombuffer(mask, dtype=np.uint8).reshape(
        SEQUENCE_LENGTH, 11, 64, 64
    )
    visible_masks = mask_frames != 0
    visible_by_frame = []
    for timestep in (0, SEQUENCE_LENGTH - 1):
        slot_support = visible_masks[timestep].any(axis=(1, 2))
        visible_by_frame.append((np.flatnonzero(slot_support[1:]) + 1).tolist())

    def pixel_coverage(timestep: int) -> dict[str, int]:
        foreground_count = visible_masks[timestep, 1:].sum(axis=0)
        return {
            "uncovered_pixels": int(np.count_nonzero(foreground_count == 0)),
            "overlapping_pixels": int(np.count_nonzero(foreground_count > 1)),
        }

    def nonzero_pixels_by_slot(timestep: int) -> list[int]:
        return np.count_nonzero(visible_masks[timestep], axis=(1, 2)).tolist()

    return {
        "first_frame_visible_slots": visible_by_frame[0],
        "last_frame_visible_slots": visible_by_frame[1],
        "same_slot_visible_at_both_endpoints": sorted(
            set(visible_by_frame[0]) & set(visible_by_frame[1])
        ),
        "mask_values": np.unique(mask_frames).tolist(),
        "background_mask_nonzero_pixels": {
            "first_frame": int(np.count_nonzero(visible_masks[0, 0])),
            "last_frame": int(
                np.count_nonzero(visible_masks[SEQUENCE_LENGTH - 1, 0])
            ),
        },
        "first_frame_nonzero_pixels_by_slot": nonzero_pixels_by_slot(0),
        "last_frame_nonzero_pixels_by_slot": nonzero_pixels_by_slot(
            SEQUENCE_LENGTH - 1
        ),
        "first_frame_pixel_coverage": pixel_coverage(0),
        "last_frame_pixel_coverage": pixel_coverage(SEQUENCE_LENGTH - 1),
    }


def audit_camera_temporal_support(camera: list[float]) -> dict[str, Any]:
    """Measure finite camera-pose changes over the 33-frame clip."""
    if len(camera) != CAMERA_FLOATS or not all(math.isfinite(value) for value in camera):
        raise ValueError("unexpected or non-finite camera_matrix")
    frames = [camera[index * 16 : (index + 1) * 16] for index in range(SEQUENCE_LENGTH)]
    changed_frames = sum(
        frames[index] != frames[index - 1] for index in range(1, SEQUENCE_LENGTH)
    )
    return {
        "unique_pose_count": len({struct.pack("<16f", *frame) for frame in frames}),
        "records_with_camera_motion": int(changed_frames > 0),
        "changed_adjacent_frame_pairs": changed_frames,
        "first_last_mean_abs_difference": sum(
            abs(first - last) for first, last in zip(frames[0], frames[-1], strict=True)
        )
        / 16,
    }


def audit_shard(item: dict[str, str]) -> dict[str, Any]:
    size = int(item["size"])
    if size > MAX_SHARD_BYTES:
        raise ValueError("shard exceeds the bounded in-memory download size")
    url = (
        GCS_OBJECT_URL
        + urllib.parse.quote(item["name"], safe="")
        + "?alt=media&generation="
        + urllib.parse.quote(item["generation"], safe="")
    )
    request = urllib.request.Request(url, headers={"User-Agent": "tiny-omni-decision-audit/1"})
    response_md5 = hashlib.md5()
    response_bytes = 0
    decoder = zlib.decompressobj()
    tfrecord_buffer = bytearray()
    records_seen = 0
    non_finite_position_values = 0
    position_mask_totals: Counter[str] = Counter()
    position_mask_by_entity: dict[str, Counter[str]] = {
        str(entity): Counter() for entity in range(11)
    }
    temporal_mask_totals: dict[str, Any] = {
        "records": 0,
        "mask_value_counts": Counter(),
        "first_frame_visible_slot_counts": Counter(),
        "last_frame_visible_slot_counts": Counter(),
        "same_slot_visible_at_both_endpoints_counts": Counter(),
        "first_frame_visible_by_slot": Counter(),
        "last_frame_visible_by_slot": Counter(),
        "same_slot_visible_at_both_endpoints_by_slot": Counter(),
        "first_frame_nonzero_pixels_by_slot": Counter(),
        "last_frame_nonzero_pixels_by_slot": Counter(),
        "first_frame_uncovered_pixels": 0,
        "first_frame_overlapping_pixels": 0,
        "last_frame_uncovered_pixels": 0,
        "last_frame_overlapping_pixels": 0,
    }
    camera_temporal_totals: Counter[str] = Counter()

    def accumulate_temporal_mask_stats(stats: dict[str, Any]) -> None:
        temporal_mask_totals["records"] += 1
        temporal_mask_totals["mask_value_counts"].update(map(str, stats["mask_values"]))
        for field, counter_name in (
            ("first_frame_visible_slots", "first_frame_visible_slot_counts"),
            ("last_frame_visible_slots", "last_frame_visible_slot_counts"),
            (
                "same_slot_visible_at_both_endpoints",
                "same_slot_visible_at_both_endpoints_counts",
            ),
        ):
            slots = stats[field]
            temporal_mask_totals[counter_name][str(len(slots))] += 1
            by_slot_name = {
                "first_frame_visible_slots": "first_frame_visible_by_slot",
                "last_frame_visible_slots": "last_frame_visible_by_slot",
                "same_slot_visible_at_both_endpoints": (
                    "same_slot_visible_at_both_endpoints_by_slot"
                ),
            }[field]
            temporal_mask_totals[by_slot_name].update(map(str, slots))
        for frame_key in ("first_frame", "last_frame"):
            for coverage_key in ("uncovered_pixels", "overlapping_pixels"):
                key = f"{frame_key}_{coverage_key}"
                temporal_mask_totals[key] += stats[f"{frame_key}_pixel_coverage"][
                    coverage_key
                ]
            temporal_mask_totals[f"{frame_key}_nonzero_pixels_by_slot"].update(
                {
                    str(slot): pixels
                    for slot, pixels in enumerate(
                        stats[f"{frame_key}_nonzero_pixels_by_slot"]
                    )
                }
            )

    signature_counts: Counter[str] = Counter()
    record_identities: list[dict[str, str]] = []
    shape_counts: Counter[tuple[tuple[str, int], ...]] = Counter()
    with urllib.request.urlopen(request, timeout=90) as response:
        while True:
            chunk = response.read(READ_CHUNK_BYTES)
            if not chunk:
                break
            response_bytes += len(chunk)
            if response_bytes > size:
                raise ValueError("download exceeded the pinned shard size")
            response_md5.update(chunk)
            tfrecord_buffer.extend(decoder.decompress(chunk))
            records, consumed = _parse_tfrecord_buffer(tfrecord_buffer, verify_crc=False)
            for record in records:
                (
                    shape,
                    identities,
                    invalid_positions,
                    position_mask_stats,
                    temporal_mask_stats,
                    camera_stats,
                ) = _audit_record(record)
                shape_counts[tuple(sorted(shape.items()))] += 1
                signature_counts[identities["initial_state_group_id"]] += 1
                record_identities.append(identities)
                non_finite_position_values += invalid_positions
                position_mask_totals.update(position_mask_stats["totals"])
                for entity, entity_stats in position_mask_stats["by_entity_slot"].items():
                    position_mask_by_entity[entity].update(entity_stats)
                accumulate_temporal_mask_stats(temporal_mask_stats)
                camera_temporal_totals.update(camera_stats)
                records_seen += 1
            if consumed:
                del tfrecord_buffer[:consumed]

    tfrecord_buffer.extend(decoder.flush())
    records, consumed = _parse_tfrecord_buffer(
        tfrecord_buffer, final=True, verify_crc=False
    )
    for record in records:
        (
            shape,
            identities,
            invalid_positions,
            position_mask_stats,
            temporal_mask_stats,
            camera_stats,
        ) = _audit_record(record)
        shape_counts[tuple(sorted(shape.items()))] += 1
        signature_counts[identities["initial_state_group_id"]] += 1
        record_identities.append(identities)
        non_finite_position_values += invalid_positions
        position_mask_totals.update(position_mask_stats["totals"])
        for entity, entity_stats in position_mask_stats["by_entity_slot"].items():
            position_mask_by_entity[entity].update(entity_stats)
        accumulate_temporal_mask_stats(temporal_mask_stats)
        camera_temporal_totals.update(camera_stats)
        records_seen += 1
    del tfrecord_buffer[:consumed]
    if tfrecord_buffer:
        raise ValueError("unconsumed bytes remain after shard parsing")
    if not decoder.eof:
        raise ValueError("truncated zlib stream")
    actual_md5 = base64.b64encode(response_md5.digest()).decode("ascii")
    if response_bytes != size:
        raise ValueError("downloaded byte length differs from pinned object metadata")
    if actual_md5 != item["md5Hash"]:
        raise ValueError("GCS MD5 verification failed")
    if len(shape_counts) != 1:
        raise ValueError("inconsistent CATER record tensor shapes within shard")

    return {
        "name": item["name"],
        "generation": item["generation"],
        "bytes": response_bytes,
        "gcs_md5_base64": actual_md5,
        "tfrecord_frame_crc_verified": False,
        "records": records_seen,
        "non_finite_object_position_values": non_finite_position_values,
        "position_mask_alignment": {
            "totals": dict(position_mask_totals),
            "by_entity_slot": {
                entity: dict(stats) for entity, stats in position_mask_by_entity.items()
            },
        },
        "temporal_mask_support": {
            key: dict(value) if isinstance(value, Counter) else value
            for key, value in temporal_mask_totals.items()
        },
        "camera_temporal_support": {
            "records": records_seen,
            "records_with_camera_motion": camera_temporal_totals[
                "records_with_camera_motion"
            ],
            "total_unique_pose_count": camera_temporal_totals["unique_pose_count"],
            "total_changed_adjacent_frame_pairs": camera_temporal_totals[
                "changed_adjacent_frame_pairs"
            ],
            "mean_first_last_pose_abs_difference": (
                camera_temporal_totals["first_last_mean_abs_difference"]
                / records_seen
                if records_seen
                else 0.0
            ),
        },
        "unique_initial_state_signatures": len(signature_counts),
        "duplicate_initial_state_signature_rows": records_seen - len(signature_counts),
        "record_identities": record_identities,
        "record_feature_shapes": dict(next(iter(shape_counts))),
    }


def _load_or_audit_shard(
    item: dict[str, str],
    *,
    index: int,
    inventory_sha256: str,
    audit_code_sha256: str,
    progress_dir: Path | None,
) -> dict[str, Any]:
    progress_path = progress_dir / f"shard-{index:03d}.json" if progress_dir else None
    if progress_path is not None and progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if (
            progress.get("schema_version") != 1
            or progress.get("shard_index") != index
            or progress.get("inventory_sha256") != inventory_sha256
            or progress.get("audit_code_sha256") != audit_code_sha256
            or progress.get("pinned_object") != item
        ):
            raise ValueError(f"progress receipt does not match pinned shard {index}")
        return progress["result"]

    result = audit_shard(item)
    if progress_path is not None:
        progress = {
            "schema_version": 1,
            "shard_index": index,
            "inventory_sha256": inventory_sha256,
            "audit_code_sha256": audit_code_sha256,
            "pinned_object": item,
            "result": result,
        }
        temporary_path = progress_path.with_suffix(".json.tmp")
        temporary_path.write_text(json.dumps(progress, separators=(",", ":")), encoding="utf-8")
        os.replace(temporary_path, progress_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--progress-dir", type=Path)
    parser.add_argument("--shard-indexes", nargs="+", type=int, default=[0, 50, 99])
    args = parser.parse_args()
    inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
    items = inventory["train_shards"]
    indexes = sorted(set(args.shard_indexes))
    if any(index < 0 or index >= len(items) for index in indexes):
        parser.error("every shard index must exist in train_shards")
    if len(indexes) != len(args.shard_indexes):
        parser.error("duplicate shard indexes are not allowed")
    inventory_sha256 = hashlib.sha256(args.inventory.read_bytes()).hexdigest()
    audit_code_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if args.progress_dir:
        args.progress_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for completed, index in enumerate(indexes, start=1):
        try:
            results.append(
                _load_or_audit_shard(
                    items[index],
                    index=index,
                    inventory_sha256=inventory_sha256,
                    audit_code_sha256=audit_code_sha256,
                    progress_dir=args.progress_dir,
                )
            )
        except Exception as error:
            raise RuntimeError(
                f"TRAIN shard {index} failed ({completed}/{len(indexes)}): {error}"
            ) from error
        print(
            f"Audited TRAIN shard {index} ({completed}/{len(indexes)})",
            file=sys.stderr,
            flush=True,
        )
    all_records = [
        identity
        for shard in results
        for identity in shard["record_identities"]
    ]
    split_manifest = make_grouped_splits(all_records)
    for shard in results:
        del shard["record_identities"]
    receipt = {
        "schema_version": 1,
        "status": "PASS_PINNED_TRAIN_SHARD_PREFLIGHT",
        "source_revision": inventory["source_revision"],
        "inventory_sha256": inventory_sha256,
        "audit_code_sha256": audit_code_sha256,
        "shard_indexes": indexes,
        "shards": results,
        "total_records": sum(item["records"] for item in results),
        "total_bytes_streamed": sum(item["bytes"] for item in results),
        "all_train_initial_state_signature_groups": len(
            {record["initial_state_group_id"] for record in all_records}
        ),
        "cross_shard_duplicate_initial_state_rows": len(all_records)
        - len({record["initial_state_group_id"] for record in all_records}),
        "split_manifest": split_manifest,
        "raw_shard_files_persisted": False,
        "gpu_used": False,
        "all_train_data_integrity_scanned": True,
        "validation_or_test_split_payloads_accessed": False,
        "sealed_evaluation_labels_or_metrics_read": False,
        "created_utc": datetime.now(UTC).isoformat(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": receipt["status"],
                "source_revision": receipt["source_revision"],
                "audit_code_sha256": receipt["audit_code_sha256"],
                "total_records": receipt["total_records"],
                "total_bytes_streamed": receipt["total_bytes_streamed"],
                "all_train_initial_state_signature_groups": receipt[
                    "all_train_initial_state_signature_groups"
                ],
                "cross_shard_duplicate_initial_state_rows": receipt[
                    "cross_shard_duplicate_initial_state_rows"
                ],
                "split_counts": receipt["split_manifest"]["counts"],
                "output": str(args.output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
