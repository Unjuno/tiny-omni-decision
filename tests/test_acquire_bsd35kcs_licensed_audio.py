from __future__ import annotations

import io
import wave
import zipfile

import pytest

from scripts.pretrained_reuse.acquire_bsd35kcs_licensed_audio import (
    _data_start,
    _unpack_audio,
    _validate_wav,
    parse_multipart_ranges,
)


def test_multipart_parser_uses_declared_lengths_even_if_payload_has_boundary_bytes() -> None:
    boundary = b"--EOSMULTIPARTBOUNDARY"
    payload1 = b"wav" + boundary + b"inside"
    payload2 = b"second"
    body = (
        b"\n"
        + boundary
        + b"\nContent-Type: application/octet-stream\nContent-Range: bytes 10-"
        + str(9 + len(payload1)).encode()
        + b"/1000\n\n"
        + payload1
        + b"\n"
        + boundary
        + b"\nContent-Type: application/octet-stream\nContent-Range: bytes 50-"
        + str(49 + len(payload2)).encode()
        + b"/1000\n\n"
        + payload2
        + b"\n"
        + boundary
        + b"--\n"
    )
    result = parse_multipart_ranges(
        body, [(10, 9 + len(payload1)), (50, 49 + len(payload2))], total_size=1000
    )
    assert result[(10, 9 + len(payload1))] == payload1
    assert result[(50, 49 + len(payload2))] == payload2


def test_zip_header_name_and_deflate_payload_are_checked() -> None:
    raw = b"approved sound fixture" * 17
    memory_file = io.BytesIO()
    with zipfile.ZipFile(memory_file, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("audio/123.wav", raw)
    archive_bytes = memory_file.getvalue()
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        info = archive.getinfo("audio/123.wav")
        header_and_name = archive_bytes[
            info.header_offset : info.header_offset + 30 + len(info.filename)
        ]
        data_offset = _data_start(info, header_and_name)
        compressed = archive_bytes[data_offset : data_offset + info.compress_size]
        assert _unpack_audio(info, compressed) == raw
        with pytest.raises(ValueError, match="filename mismatch"):
            _data_start(info, header_and_name[:30] + b"audio/999.wav")


def test_wave_validation_checks_pcm_shape_and_decodes_frames() -> None:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(44_100)
        output.writeframes(b"\0\0" * 441)
    stats = _validate_wav(buffer.getvalue())
    assert stats["channels"] == 1
    assert stats["sample_rate"] == 44_100
    assert stats["frames"] == 441


def test_wave_validation_rejects_wrong_audio_contract() -> None:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setnchannels(2)
        output.setsampwidth(2)
        output.setframerate(44_100)
        output.writeframes(b"\0\0\0\0" * 10)
    with pytest.raises(ValueError, match="mono 44.1 kHz 16-bit"):
        _validate_wav(buffer.getvalue())
