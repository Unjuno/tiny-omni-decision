from __future__ import annotations

import binascii
import struct
import zlib

from scripts.audit_bridgedata_language_content import (
    decompress_member,
    extract_language_block,
    merge_ranges,
    normalize_instruction,
    parse_multipart_ranges,
)


def test_normalizer_removes_confidence_and_normalizes_case_whitespace() -> None:
    assert normalize_instruction("  Put Pear\nconfidence: 0.99\nIN  Bowl  ") == "put pear in bowl"


def test_language_member_block_and_crc_are_verified() -> None:
    name = b"raw/session/lang.txt"
    payload = b"move the object"
    crc = binascii.crc32(payload) & 0xFFFFFFFF
    header = struct.pack(
        "<IHHHHHIIIHH",
        0x04034B50,
        20,
        0x0800,
        0,
        0,
        0,
        crc,
        len(payload),
        len(payload),
        len(name),
        0,
    )
    member = {
        "name": name.decode(),
        "compression_method": 0,
        "compressed_bytes": len(payload),
        "uncompressed_bytes": len(payload),
        "crc32": f"{crc:08x}",
    }
    block = header + name + payload

    compressed = extract_language_block(block, member)

    assert decompress_member(compressed, member) == payload


def test_multipart_range_parser_maps_parts_by_offset() -> None:
    boundary = "unit-boundary"
    body = (
        f"--{boundary}\r\nContent-Range: bytes 20-22/100\r\n\r\nabc\r\n"
        f"--{boundary}\r\nContent-Range: bytes 2-3/100\r\n\r\nde\r\n"
        f"--{boundary}--\r\n"
    ).encode()

    assert parse_multipart_ranges(f"multipart/byteranges; boundary={boundary}", body) == {
        20: b"abc",
        2: b"de",
    }


def test_deflate_language_payload_is_bounded_and_crc_checked() -> None:
    payload = b"repeat the task"
    compressed = zlib.compressobj(wbits=-15)
    stored = compressed.compress(payload) + compressed.flush()
    crc = binascii.crc32(payload) & 0xFFFFFFFF
    member = {
        "name": "lang.txt",
        "compression_method": 8,
        "compressed_bytes": len(stored),
        "uncompressed_bytes": len(payload),
        "crc32": f"{crc:08x}",
    }

    assert decompress_member(stored, member) == payload


def test_range_coalescing_handles_overlap_and_adjacency() -> None:
    assert merge_ranges([(20, 30), (0, 10), (8, 22), (31, 40), (50, 55)]) == [
        (0, 40),
        (50, 55),
    ]
