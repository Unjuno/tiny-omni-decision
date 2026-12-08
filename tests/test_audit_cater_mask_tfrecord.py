import math
import struct

import pytest

from scripts.pretrained_reuse.audit_cater_mask_tfrecord import (
    MASK_BYTES,
    POSITION_FLOATS,
    _float_list,
    _parse_tfrecord_buffer,
    count_position_mask_consistency,
    crc32c,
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
    mask[0] = 1
    positions = [0.0] * POSITION_FLOATS
    positions[0] = math.nan
    positions[33 * 3] = math.nan

    result = count_position_mask_consistency(bytes(mask), positions)

    assert result["totals"]["visible_entity_frame_slots"] == 1
    assert result["totals"]["non_finite_position_entity_frame_slots"] == 2
    assert result["totals"]["visible_slots_with_non_finite_positions"] == 1
    assert result["by_entity_slot"]["0"]["visible_slots_with_non_finite_positions"] == 1
    assert result["by_entity_slot"]["1"]["non_finite_position_entity_frame_slots"] == 1
