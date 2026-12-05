from __future__ import annotations

import hashlib
import json
import wave
from pathlib import Path

import pytest

from scripts.pretrained_reuse.audit_bsd35kcs_audio_content import audit_audio_content


def _write_wav(path: Path, samples: list[int]) -> bytes:
    import io

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(44_100)
        frames = b"".join(
            sample.to_bytes(2, "little", signed=True) for sample in samples
        )
        target.writeframes(frames)
    payload = buffer.getvalue()
    path.write_bytes(payload)
    return payload


def _record(path: Path, sound_id: str, samples: list[int]) -> dict[str, object]:
    payload = _write_wav(path, samples)
    return {
        "sound_id": sound_id,
        "relative_path": f"audio/{path.name}",
        "file_bytes": len(payload),
        "file_sha256": hashlib.sha256(payload).hexdigest(),
        "class": "is-e",
        "uploader": "public-uploader-id",
        "audio_shape": {
            "channels": 1,
            "sample_rate": 44_100,
            "sample_width_bytes": 2,
            "duration_seconds": len(samples) / 44_100,
        },
    }


def test_content_audit_reports_signal_statistics_without_filtering(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    audio_dir = run_dir / "audio"
    audio_dir.mkdir(parents=True)
    rows = [
        _record(audio_dir / "quiet.wav", "quiet", [0, 0, 100, -100]),
        _record(audio_dir / "clipped.wav", "clipped", [32_767, -32_768, 1, 0]),
    ]
    manifest = b"".join(json.dumps(row).encode() + b"\n" for row in rows)
    (run_dir / "media-manifest.jsonl").write_bytes(manifest)

    result = audit_audio_content(run_dir)

    assert result["manifest_rows"] == result["analyzed_rows"] == 2
    assert result["verified_file_sha256_count"] == 2
    assert result["class_count"] == 1
    assert result["uploader_count"] == 1
    assert result["exact_duplicate_declared_hash_excess"] == 0
    assert result["files_with_near_full_scale_fraction_over_10pct"] == 1
    assert result["policy"] == "descriptive only; no example is excluded or relabeled"
    assert result["manifest_sha256"] == hashlib.sha256(manifest).hexdigest()


def test_content_audit_fails_closed_on_manifest_size_mismatch(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    audio_dir = run_dir / "audio"
    audio_dir.mkdir(parents=True)
    row = _record(audio_dir / "bad.wav", "bad", [1, 2, 3])
    row["file_bytes"] = int(row["file_bytes"]) + 1
    (run_dir / "media-manifest.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="file size differs from manifest"):
        audit_audio_content(run_dir)


def test_content_audit_fails_closed_on_media_hash_mismatch(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    audio_dir = run_dir / "audio"
    audio_dir.mkdir(parents=True)
    row = _record(audio_dir / "bad-hash.wav", "bad-hash", [1, 2, 3])
    (audio_dir / "bad-hash.wav").write_bytes(b"x" * int(row["file_bytes"]))
    (run_dir / "media-manifest.jsonl").write_text(
        json.dumps(row) + "\n", encoding="utf-8"
    )

    with pytest.raises(ValueError, match="file SHA-256 differs from manifest"):
        audit_audio_content(run_dir)


def test_content_audit_fails_closed_on_manifest_shape_mismatch(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    audio_dir = run_dir / "audio"
    audio_dir.mkdir(parents=True)
    row = _record(audio_dir / "bad-shape.wav", "bad-shape", [1, 2, 3])
    row["audio_shape"]["duration_seconds"] = 1.0
    (run_dir / "media-manifest.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="audio shape differs from manifest"):
        audit_audio_content(run_dir)
