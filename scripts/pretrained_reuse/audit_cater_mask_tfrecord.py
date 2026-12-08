"""Bounded, in-memory audit of pinned CATER-with-masks TFRecord shards."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import struct
import urllib.parse
import urllib.request
import zlib
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

GCS_OBJECT_URL = "https://storage.googleapis.com/storage/v1/b/multi-object-datasets/o/"
READ_CHUNK_BYTES = 1024 * 1024
MAX_RECORD_BYTES = 8 * 1024 * 1024
MAX_SHARD_BYTES = 100 * 1024 * 1024
SEQUENCE_LENGTH = 33
IMAGE_BYTES = SEQUENCE_LENGTH * 64 * 64 * 3
MASK_BYTES = SEQUENCE_LENGTH * 11 * 64 * 64
CAMERA_FLOATS = SEQUENCE_LENGTH * 4 * 4
POSITION_FLOATS = 11 * SEQUENCE_LENGTH * 3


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


def _audit_record(record: bytes) -> tuple[dict[str, int], str, int, dict[str, Any]]:
    example = parse_example(record)
    position_mask_stats = count_position_mask_consistency(
        example["mask"], example["object_positions"]
    )
    # Hash the first RGB frame, its masks, the initial camera, and initial
    # object coordinates. This is a duplicate-scene heuristic, not proof of
    # physical-scene independence.
    signature = hashlib.sha256()
    signature.update(example["image"][: 64 * 64 * 3])
    signature.update(example["mask"][: 11 * 64 * 64])
    signature.update(struct.pack("<16f", *example["camera_matrix"][:16]))
    positions = example["object_positions"]
    first_frame_positions = [
        positions[entity * SEQUENCE_LENGTH * 3 + axis]
        for entity in range(11)
        for axis in range(3)
    ]
    signature.update(struct.pack("<33f", *first_frame_positions))
    return {
        "image_bytes": len(example["image"]),
        "mask_bytes": len(example["mask"]),
        "camera_floats": len(example["camera_matrix"]),
        "position_floats": len(example["object_positions"]),
    }, signature.hexdigest(), example["non_finite_position_values"], position_mask_stats


def count_position_mask_consistency(mask: bytes, positions: list[float]) -> dict[str, Any]:
    """Count visible entity-frame masks and non-finite position alignment."""
    if len(mask) != MASK_BYTES or len(positions) != POSITION_FLOATS:
        raise ValueError("unexpected mask or object_positions size")
    by_entity = {
        str(entity): {
            "visible_entity_frame_slots": 0,
            "non_finite_position_entity_frame_slots": 0,
            "visible_slots_with_non_finite_positions": 0,
        }
        for entity in range(11)
    }
    for entity in range(11):
        for timestep in range(SEQUENCE_LENGTH):
            mask_start = (timestep * 11 + entity) * 64 * 64
            mask_end = mask_start + 64 * 64
            visible = mask.count(0, mask_start, mask_end) != 64 * 64
            position_start = entity * SEQUENCE_LENGTH * 3 + timestep * 3
            position = positions[position_start : position_start + 3]
            invalid = not all(math.isfinite(value) for value in position)
            stats = by_entity[str(entity)]
            stats["visible_entity_frame_slots"] += int(visible)
            stats["non_finite_position_entity_frame_slots"] += int(invalid)
            stats["visible_slots_with_non_finite_positions"] += int(visible and invalid)
    totals = {
        key: sum(stats[key] for stats in by_entity.values())
        for key in next(iter(by_entity.values()))
    }
    return {"totals": totals, "by_entity_slot": by_entity}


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
    signature_counts: Counter[str] = Counter()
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
                shape, signature, invalid_positions, position_mask_stats = _audit_record(record)
                shape_counts[tuple(sorted(shape.items()))] += 1
                signature_counts[signature] += 1
                non_finite_position_values += invalid_positions
                position_mask_totals.update(position_mask_stats["totals"])
                for entity, entity_stats in position_mask_stats["by_entity_slot"].items():
                    position_mask_by_entity[entity].update(entity_stats)
                records_seen += 1
            if consumed:
                del tfrecord_buffer[:consumed]

    tfrecord_buffer.extend(decoder.flush())
    records, consumed = _parse_tfrecord_buffer(
        tfrecord_buffer, final=True, verify_crc=False
    )
    for record in records:
        shape, signature, invalid_positions, position_mask_stats = _audit_record(record)
        shape_counts[tuple(sorted(shape.items()))] += 1
        signature_counts[signature] += 1
        non_finite_position_values += invalid_positions
        position_mask_totals.update(position_mask_stats["totals"])
        for entity, entity_stats in position_mask_stats["by_entity_slot"].items():
            position_mask_by_entity[entity].update(entity_stats)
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
        "unique_initial_state_signatures": len(signature_counts),
        "duplicate_initial_state_signature_rows": records_seen - len(signature_counts),
        "record_feature_shapes": dict(next(iter(shape_counts))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard-indexes", nargs="+", type=int, default=[0, 50, 99])
    args = parser.parse_args()
    inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
    items = inventory["train_shards"]
    indexes = sorted(set(args.shard_indexes))
    if any(index < 0 or index >= len(items) for index in indexes):
        parser.error("every shard index must exist in train_shards")
    if len(indexes) != len(args.shard_indexes):
        parser.error("duplicate shard indexes are not allowed")
    results = [audit_shard(items[index]) for index in indexes]
    receipt = {
        "schema_version": 1,
        "status": "PASS_PINNED_TRAIN_SHARD_PREFLIGHT",
        "source_revision": inventory["source_revision"],
        "inventory_sha256": hashlib.sha256(args.inventory.read_bytes()).hexdigest(),
        "shard_indexes": indexes,
        "shards": results,
        "total_records": sum(item["records"] for item in results),
        "total_bytes_streamed": sum(item["bytes"] for item in results),
        "raw_shard_files_persisted": False,
        "gpu_used": False,
        "validation_test_or_sealed_audit_opened": False,
        "created_utc": datetime.now(UTC).isoformat(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
