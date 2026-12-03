from __future__ import annotations

import hashlib
import io
import json
import struct
import wave
from pathlib import Path

import pytest

from scripts.pretrained_reuse.audit_bsd35kcs_decoded_audio_identity import (
    audit_decoded_identity,
    decoded_audio_identity,
    write_report_new,
)


def _wav(samples: bytes, *, channels: int = 1, sample_rate: int = 44_100) -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as audio:
        audio.setnchannels(channels)
        audio.setsampwidth(2)
        audio.setframerate(sample_rate)
        audio.writeframes(samples)
    return output.getvalue()


def _add_info_chunk(payload: bytes) -> bytes:
    info = b"INFO" + b"INAM" + struct.pack("<I", 5) + b"title"
    list_chunk = b"LIST" + struct.pack("<I", len(info)) + info + b"\0"
    return (
        payload[:4]
        + struct.pack("<I", len(payload) - 8 + len(list_chunk))
        + payload[8:]
        + list_chunk
    )


def test_metadata_only_container_changes_keep_decoded_identity() -> None:
    plain = _wav(b"\x01\x00\xfe\xff")
    tagged = _add_info_chunk(plain)
    assert hashlib.sha256(plain).digest() != hashlib.sha256(tagged).digest()
    assert decoded_audio_identity(plain) == decoded_audio_identity(tagged)


def test_audio_identity_binds_rate_channel_layout_and_exact_samples() -> None:
    pcm = b"\x01\x00\xfe\xff"
    reference = decoded_audio_identity(_wav(pcm))
    assert decoded_audio_identity(_wav(pcm, sample_rate=22_050)) != reference
    assert decoded_audio_identity(_wav(pcm, channels=2)) != reference
    assert decoded_audio_identity(_wav(b"\x02\x00\xfe\xff")) != reference


def test_prefix_audit_verifies_manifest_and_reports_only_aggregate_counts(tmp_path: Path) -> None:
    run = tmp_path / "run"
    audio = run / "audio"
    audio.mkdir(parents=True)
    wav_a = _wav(b"\x01\x00\xfe\xff")
    wav_b = _add_info_chunk(wav_a)
    rows = []
    for index, payload in enumerate((wav_a, wav_b)):
        relative = f"audio/{index}.wav"
        (run / relative).write_bytes(payload)
        rows.append(
            {
                "relative_path": relative,
                "file_sha256": hashlib.sha256(payload).hexdigest(),
                "class": "sound-a",
                "uploader": f"uploader-{index}",
            }
        )
    manifest = b"".join(json.dumps(row).encode() + b"\n" for row in rows)
    (run / "media-manifest.jsonl").write_bytes(manifest)
    result = audit_decoded_identity(
        run,
        expected_prefix_rows=2,
        expected_prefix_sha256=hashlib.sha256(manifest).hexdigest(),
    )
    assert result["decoded_audio_identity"]["duplicate_groups"] == 1
    assert result["decoded_duplicate_groups_with_container_variation"] == 1
    assert result["encoded_file_identity"]["duplicate_groups"] == 0
    assert result["all_encoded_file_hashes_verified"] is True
    assert result["fit_admission"] is False
    assert "relative_path" not in result


def test_prefix_audit_fails_closed_when_manifest_hash_changes(tmp_path: Path) -> None:
    run = tmp_path / "run"
    (run / "audio").mkdir(parents=True)
    (run / "audio/a.wav").write_bytes(_wav(b"\x00\x00\x01\x00"))
    row = {
        "relative_path": "audio/a.wav",
        "file_sha256": hashlib.sha256((run / "audio/a.wav").read_bytes()).hexdigest(),
    }
    (run / "media-manifest.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="manifest prefix SHA-256 mismatch"):
        audit_decoded_identity(run, expected_prefix_rows=1, expected_prefix_sha256="0" * 64)


def test_report_writer_refuses_to_overwrite_existing_artifact(tmp_path: Path) -> None:
    path = tmp_path / "audit.json"
    path.write_text("preserve me", encoding="utf-8")
    with pytest.raises(FileExistsError):
        write_report_new(path, {"status": "new"})
    assert path.read_text(encoding="utf-8") == "preserve me"
