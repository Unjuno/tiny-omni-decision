from __future__ import annotations

import hashlib
import http.client
import io
import json
import wave
import zipfile

import pytest

from scripts.pretrained_reuse.acquire_bsd35kcs_licensed_audio import (
    _data_start,
    _select_rows,
    _unpack_audio,
    _validate_wav,
    _verify_partial_resume,
    fetch_ranges,
    parse_multipart_ranges,
)
from scripts.pretrained_reuse.inspect_bsd35kcs_remote_audio_zip import BSD35K_AUDIO_MD5


def test_explicit_acquisition_ids_are_sorted_and_must_be_eligible() -> None:
    rows = [
        {"sound_id": "102", "license_id": "CC0-1.0"},
        {"sound_id": "101", "license_id": "CC-BY-4.0"},
    ]
    selected = _select_rows(rows, limit=None, include_ids={"102", "101"})
    assert [row["sound_id"] for row in selected] == ["101", "102"]
    with pytest.raises(ValueError, match="absent from the pinned eligible corpus"):
        _select_rows(rows, limit=None, include_ids={"999"})
    with pytest.raises(ValueError, match="cannot be combined"):
        _select_rows(rows, limit=1, include_ids={"101"})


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


def test_multipart_parser_accepts_payload_after_single_content_range_line_ending() -> None:
    boundary = b"--EOSMULTIPARTBOUNDARY"
    payload1 = b"\xd4\xbc\x63\xb8" * 8
    payload2 = b"\xf3\x8a\x11"
    body = (
        b"\n"
        + boundary
        + b"\nContent-Type: application/octet-stream\nContent-Range: bytes 10-41/1000\n"
        + payload1
        + b"\n"
        + boundary
        + b"\nContent-Type: application/octet-stream\nContent-Range: bytes 50-52/1000\n"
        + payload2
        + b"\n"
        + boundary
        + b"--\n"
    )

    result = parse_multipart_ranges(body, [(10, 41), (50, 52)], total_size=1000)

    assert result[(10, 41)] == payload1
    assert result[(50, 52)] == payload2


def test_fetch_ranges_retries_a_truncated_http_response(monkeypatch) -> None:
    from scripts.pretrained_reuse import acquire_bsd35kcs_licensed_audio as acquisition

    payload = b"verified-range"
    requested_range = (10, 10 + len(payload) - 1)
    calls = 0
    delays: list[float] = []

    class Response:
        status = 206

        def __init__(self, *, truncated: bool) -> None:
            self.headers = {
                "Content-Range": f"bytes {requested_range[0]}-{requested_range[1]}/1000"
            }
            self.truncated = truncated

        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            return None

        def read(self) -> bytes:
            if self.truncated:
                raise http.client.IncompleteRead(b"partial", len(payload) - 7)
            return payload

    def fake_urlopen(_request, *, timeout):
        nonlocal calls
        assert timeout == 180
        calls += 1
        return Response(truncated=calls == 1)

    monkeypatch.setattr(acquisition.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(acquisition.time, "sleep", delays.append)

    result = fetch_ranges(
        "https://example.test/audio.zip",
        [requested_range],
        total_size=1000,
        attempts=3,
    )

    assert result == {requested_range: payload}
    assert calls == 2
    assert delays == [5]


def test_partial_resume_requires_and_accepts_verified_selected_prefix(tmp_path) -> None:
    rows = [
        {"sound_id": "101", "class": "fx-a", "license_id": "CC0-1.0", "uploader": "u1"},
        {"sound_id": "102", "class": "fx-b", "license_id": "CC-BY-4.0", "uploader": "u2"},
    ]
    partial = tmp_path / "partial"
    audio_dir = partial / "audio"
    audio_dir.mkdir(parents=True)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(44_100)
        output.writeframes(b"\0\0" * 441)
    payload = buffer.getvalue()
    (audio_dir / "101.wav").write_bytes(payload)
    record = {
        "sound_id": "101",
        "relative_path": "audio/101.wav",
        "class": "fx-a",
        "license": "CC0-1.0",
        "uploader": "u1",
        "file_bytes": len(payload),
        "file_sha256": hashlib.sha256(payload).hexdigest(),
        "audio_shape": _validate_wav(payload),
    }
    manifest = (json.dumps(record, sort_keys=True) + "\n").encode()
    (partial / "media-manifest.jsonl").write_bytes(manifest)
    (partial / "run-metadata.json").write_text(
        json.dumps(
            {
                "status": "IN_PROGRESS",
                "source_url": "https://example.test/audio.zip",
                "archive_size_bytes": 1234,
                "archive_md5_publisher_pin": BSD35K_AUDIO_MD5,
                "selected_examples": 2,
                "selected_ids_sha256": hashlib.sha256(b"101\n102").hexdigest(),
                "output_dir": str(partial),
                "non_allowlisted_audio_payload_accessed": False,
                "dcase_evaluation_media_or_labels_accessed": False,
                "model_or_gpu_used": False,
            }
        ),
        encoding="utf-8",
    )

    records, exclusions = _verify_partial_resume(
        partial, rows, url="https://example.test/audio.zip", archive_size=1234
    )

    assert [item["sound_id"] for item in records] == ["101"]
    assert exclusions == []


def test_partial_resume_accepts_logged_overlong_exclusion(tmp_path) -> None:
    rows = [
        {"sound_id": "101", "class": "fx-a", "license_id": "CC0-1.0", "uploader": "u1"},
        {"sound_id": "102", "class": "fx-b", "license_id": "CC-BY-4.0", "uploader": "u2"},
    ]
    partial = tmp_path / "partial"
    audio_dir = partial / "audio"
    audio_dir.mkdir(parents=True)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(44_100)
        output.writeframes(b"\0\0" * 441)
    payload = buffer.getvalue()
    (audio_dir / "101.wav").write_bytes(payload)
    media_record = {
        "sound_id": "101",
        "relative_path": "audio/101.wav",
        "class": "fx-a",
        "license": "CC0-1.0",
        "uploader": "u1",
        "file_bytes": len(payload),
        "file_sha256": hashlib.sha256(payload).hexdigest(),
        "audio_shape": _validate_wav(payload),
    }
    (partial / "media-manifest.jsonl").write_text(json.dumps(media_record) + "\n", encoding="utf-8")
    exclusion_record = {
        "sound_id": "102",
        "class": "fx-b",
        "license": "CC-BY-4.0",
        "uploader": "u2",
        "exclusion_reason": "duration_exceeds_30_seconds",
        "file_bytes": 2_646_000,
        "file_sha256": "a" * 64,
        "audio_shape": {"duration_seconds": 30.0 + 1 / 44_100},
    }
    exclusion_manifest = (json.dumps(exclusion_record) + "\n").encode()
    (partial / "duration-exclusions.jsonl").write_bytes(exclusion_manifest)
    (partial / "run-metadata.json").write_text(
        json.dumps(
            {
                "status": "IN_PROGRESS",
                "source_url": "https://example.test/audio.zip",
                "archive_size_bytes": 1234,
                "archive_md5_publisher_pin": BSD35K_AUDIO_MD5,
                "selected_examples": 2,
                "selected_ids_sha256": hashlib.sha256(b"101\n102").hexdigest(),
                "duration_exclusions_sha256": hashlib.sha256(exclusion_manifest).hexdigest(),
                "output_dir": str(partial),
                "non_allowlisted_audio_payload_accessed": False,
                "dcase_evaluation_media_or_labels_accessed": False,
                "model_or_gpu_used": False,
            }
        ),
        encoding="utf-8",
    )

    records, exclusions = _verify_partial_resume(
        partial, rows, url="https://example.test/audio.zip", archive_size=1234
    )

    assert [item["sound_id"] for item in records] == ["101"]
    assert [item["sound_id"] for item in exclusions] == ["102"]


def test_partial_resume_rejects_modified_media(tmp_path) -> None:
    rows = [
        {"sound_id": "101", "class": "fx-a", "license_id": "CC0-1.0", "uploader": "u1"},
        {"sound_id": "102", "class": "fx-b", "license_id": "CC-BY-4.0", "uploader": "u2"},
    ]
    partial = tmp_path / "partial"
    audio_dir = partial / "audio"
    audio_dir.mkdir(parents=True)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(44_100)
        output.writeframes(b"\0\0" * 441)
    payload = buffer.getvalue()
    media_path = audio_dir / "101.wav"
    media_path.write_bytes(payload)
    record = {
        "sound_id": "101",
        "relative_path": "audio/101.wav",
        "class": "fx-a",
        "license": "CC0-1.0",
        "uploader": "u1",
        "file_bytes": len(payload),
        "file_sha256": hashlib.sha256(payload).hexdigest(),
        "audio_shape": _validate_wav(payload),
    }
    (partial / "media-manifest.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
    (partial / "run-metadata.json").write_text(
        json.dumps(
            {
                "status": "IN_PROGRESS",
                "source_url": "https://example.test/audio.zip",
                "archive_size_bytes": 1234,
                "archive_md5_publisher_pin": BSD35K_AUDIO_MD5,
                "selected_examples": 2,
                "selected_ids_sha256": hashlib.sha256(b"101\n102").hexdigest(),
                "output_dir": str(partial),
                "non_allowlisted_audio_payload_accessed": False,
                "dcase_evaluation_media_or_labels_accessed": False,
                "model_or_gpu_used": False,
            }
        ),
        encoding="utf-8",
    )
    media_path.write_bytes(b"modified")

    with pytest.raises(ValueError, match="file size mismatch|file SHA-256 mismatch"):
        _verify_partial_resume(
            partial, rows, url="https://example.test/audio.zip", archive_size=1234
        )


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


def test_overlong_wav_is_excluded_but_can_be_validated_and_hashed() -> None:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(44_100)
        output.writeframes(b"\0\0" * (30 * 44_100 + 2))
    payload = buffer.getvalue()

    with pytest.raises(ValueError, match="30-second cap"):
        _validate_wav(payload)
    shape = _validate_wav(payload, allow_overlong=True)
    assert shape["duration_seconds"] > 30
