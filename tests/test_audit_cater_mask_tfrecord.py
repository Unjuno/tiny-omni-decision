import math
import struct

import pytest

from scripts.pretrained_reuse.audit_cater_mask_tfrecord import (
    MASK_BYTES,
    POSITION_FLOATS,
    _float_list,
    _load_or_audit_shard,
    _parse_tfrecord_buffer,
    audit_camera_temporal_support,
    audit_temporal_mask_support,
    count_position_mask_consistency,
    crc32c,
    make_grouped_splits,
    masked_crc32c,
    protobuf_fields,
)


def _varint(value: int) -> bytes:
    output = bytearray()
    while value > 0x7F:
        output.append((value & 0x7F) | 0x80)
        value >>= 7
    output.append(value)
    return bytes(output)


def _length_delimited(field_number: int, value: bytes) -> bytes:
    return _varint((field_number << 3) | 2) + _varint(len(value)) + value


def _float_feature(values: list[float]) -> bytes:
    packed = b"".join(struct.pack("<f", value) for value in values)
    float_list = _length_delimited(1, packed)
    return _length_delimited(2, float_list)


def _tfrecord(payload: bytes) -> bytes:
    length = struct.pack("<Q", len(payload))
    return (
        length
        + struct.pack("<I", masked_crc32c(length))
        + payload
        + struct.pack("<I", masked_crc32c(payload))
    )


def test_crc32c_matches_standard_check_value():
    assert crc32c(b"123456789") == 0xE3069283


def test_protobuf_parser_reads_supported_wire_types():
    payload = _varint(8) + _varint(17) + _length_delimited(2, b"abc")
    assert list(protobuf_fields(payload)) == [(1, 0, 17), (2, 2, b"abc")]


def test_float_list_reads_tensorflow_feature_float_values():
    assert _float_list(_float_feature([1.25, -2.5, 0.0])) == [1.25, -2.5, 0.0]


def test_tfrecord_parser_verifies_and_reads_payload():
    payload = b"sample record"
    records, consumed = _parse_tfrecord_buffer(bytearray(_tfrecord(payload)), final=True)
    assert records == [payload]
    assert consumed == len(_tfrecord(payload))


def test_tfrecord_parser_rejects_bad_crc_and_truncated_final_frame():
    frame = bytearray(_tfrecord(b"sample record"))
    frame[8] ^= 0x01
    with pytest.raises(ValueError, match="length CRC32C"):
        _parse_tfrecord_buffer(frame)
    with pytest.raises(ValueError, match="trailing bytes"):
        _parse_tfrecord_buffer(bytearray(_tfrecord(b"sample record")[:-1]), final=True)


def test_non_finite_positions_are_reported_against_visible_masks():
    mask = bytearray(MASK_BYTES)
    pixels = 64 * 64
    mask[0] = 1  # background must not count as an object mask
    mask[pixels] = 1  # mask slot 1 maps to object_positions slot 0
    mask[2 * pixels] = 1  # mask slot 2 maps to object_positions slot 1
    positions = [0.0] * POSITION_FLOATS
    positions[0] = math.nan
    positions[33 * 3 + 3] = math.nan
    positions[10 * 33 * 3] = math.nan  # unused padding row

    result = count_position_mask_consistency(bytes(mask), positions)

    assert result["mask_to_position_slot_offset"] == -1
    assert result["background_mask_slot"] == 0
    assert result["unused_position_padding_slot"] == 10
    assert result["totals"]["visible_entity_frame_slots"] == 2
    assert result["totals"]["non_finite_position_entity_frame_slots"] == 2
    assert result["totals"]["visible_slots_with_non_finite_positions"] == 1
    assert result["by_entity_slot"]["1"]["aligned_position_slot"] == 0
    assert result["by_entity_slot"]["1"]["visible_slots_with_non_finite_positions"] == 1
    assert result["by_entity_slot"]["2"]["aligned_position_slot"] == 1
    assert result["by_entity_slot"]["2"]["visible_slots_with_non_finite_positions"] == 0


def test_temporal_mask_support_counts_endpoint_slots_and_pixel_coverage():
    mask = bytearray(MASK_BYTES)
    pixels = 64 * 64
    mask[0:8] = b"\x01" * 8  # background channel
    last_frame = (33 - 1) * 11 * pixels
    mask[last_frame : last_frame + 8] = b"\x01" * 8  # background
    mask[pixels : pixels + 8] = b"\x01" * 8  # foreground object slot 1
    mask[last_frame + pixels : last_frame + pixels + 8] = b"\x01" * 8
    mask[last_frame + 2 * pixels + 8 : last_frame + 2 * pixels + 16] = b"\x01" * 8

    result = audit_temporal_mask_support(bytes(mask))

    assert result["first_frame_visible_slots"] == [1]
    assert result["last_frame_visible_slots"] == [1, 2]
    assert result["same_slot_visible_at_both_endpoints"] == [1]
    assert result["mask_values"] == [0, 1]
    assert result["first_frame_nonzero_pixels_by_slot"][:3] == [8, 8, 0]
    assert result["last_frame_nonzero_pixels_by_slot"][:3] == [8, 8, 8]
    assert result["background_mask_nonzero_pixels"] == {
        "first_frame": 8,
        "last_frame": 8,
    }
    assert result["first_frame_pixel_coverage"] == {
        "uncovered_pixels": pixels - 8,
        "overlapping_pixels": 0,
    }


def test_camera_temporal_support_detects_pose_change():
    camera = [0.0] * (33 * 16)
    camera[16 + 3] = 2.0

    result = audit_camera_temporal_support(camera)

    assert result["unique_pose_count"] == 2
    assert result["records_with_camera_motion"] == 1
    assert result["changed_adjacent_frame_pairs"] == 2
    assert result["first_last_mean_abs_difference"] == 0.0


def test_group_split_is_deterministic_and_keeps_duplicate_scenes_together():
    records = [
        {
            "sample_id": f"sample-{index}",
            "initial_state_group_id": f"scene-{index // 2}",
            "video_asset_id": f"video-{index}",
        }
        for index in range(40)
    ]

    first = make_grouped_splits(records, seed=17)
    second = make_grouped_splits(records, seed=17)

    assert first == second
    assignment = {
        record["sample_id"]: record["split"] for record in first["ordered_records"]
    }
    for index in range(0, 40, 2):
        assert assignment[f"sample-{index}"] == assignment[f"sample-{index + 1}"]
    assert first["cross_split_initial_state_group_overlap"] == 0
    assert first["cross_split_exact_video_asset_overlap"] == 0


def test_shard_progress_reuse_requires_exact_pins_and_audit_code(tmp_path, monkeypatch):
    from scripts.pretrained_reuse import audit_cater_mask_tfrecord as audit

    calls = []
    monkeypatch.setattr(
        audit,
        "audit_shard",
        lambda item: calls.append(item) or {"records": 399},
    )
    item = {"name": "train-shard-0", "size": "1", "generation": "2", "md5Hash": "m"}
    args = {
        "item": item,
        "index": 0,
        "inventory_sha256": "inventory-hash",
        "audit_code_sha256": "code-hash",
        "progress_dir": tmp_path,
    }

    assert _load_or_audit_shard(**args) == {"records": 399}
    assert _load_or_audit_shard(**args) == {"records": 399}
    assert len(calls) == 1
    with pytest.raises(ValueError, match="does not match pinned shard"):
        _load_or_audit_shard(**{**args, "inventory_sha256": "changed-inventory"})
