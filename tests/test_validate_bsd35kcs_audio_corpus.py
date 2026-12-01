from __future__ import annotations

import hashlib
import json
import wave
from pathlib import Path

import pytest

from scripts.pretrained_reuse.validate_bsd35kcs_audio_corpus import validate_corpus


def _wav(path: Path, value: int) -> bytes:
    import io

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(44_100)
        audio.writeframes((value.to_bytes(2, "little", signed=True)) * 44_100)
    data = buffer.getvalue()
    path.write_bytes(data)
    return data


def _build_run(tmp_path: Path, *, duplicate: bool = False) -> tuple[Path, list[dict[str, str]]]:
    run_dir = tmp_path / "corpus"
    audio_dir = run_dir / "audio"
    audio_dir.mkdir(parents=True)
    expected_rows = [
        {
            "sound_id": f"id-{index}",
            "uploader": f"uploader-{index}",
            "class": "fx-a",
            "license_id": "CC0-1.0" if index % 2 == 0 else "CC-BY-4.0",
        }
        for index in range(5)
    ]
    records = []
    file_hashes = []
    for index, row in enumerate(expected_rows):
        data = _wav(audio_dir / f"{row['sound_id']}.wav", 7 if duplicate else index + 1)
        file_hash = hashlib.sha256(data).hexdigest()
        file_hashes.append(file_hash)
        records.append(
            {
                "sound_id": row["sound_id"],
                "relative_path": f"audio/{row['sound_id']}.wav",
                "class": row["class"],
                "license": row["license_id"],
                "uploader": row["uploader"],
                "file_bytes": len(data),
                "file_sha256": file_hash,
                "audio_shape": {
                    "channels": 1,
                    "sample_width_bytes": 2,
                    "sample_rate_hz": 44_100,
                    "duration_seconds": 1.0,
                },
            }
        )
    manifest = "".join(json.dumps(record, sort_keys=True) + "\n" for record in records).encode()
    (run_dir / "media-manifest.jsonl").write_bytes(manifest)
    run = {
        "status": "COMPLETE",
        "non_allowlisted_audio_payload_accessed": False,
        "dcase_evaluation_media_or_labels_accessed": False,
        "model_or_gpu_used": False,
        "media_manifest_sha256": hashlib.sha256(manifest).hexdigest(),
        "completed_examples": 5,
        "selected_ids_sha256": hashlib.sha256(
            "\n".join(sorted(row["sound_id"] for row in expected_rows)).encode()
        ).hexdigest(),
        "payload_sha256_set": hashlib.sha256("\n".join(sorted(file_hashes)).encode()).hexdigest(),
        "decoded_bytes": sum(record["file_bytes"] for record in records),
    }
    (run_dir / "run-metadata.json").write_text(json.dumps(run), encoding="utf-8")
    return run_dir, expected_rows


def test_completed_corpus_passes_full_manifest_and_audio_integrity_checks(tmp_path: Path) -> None:
    run_dir, expected_rows = _build_run(tmp_path)

    result = validate_corpus(run_dir, expected_rows, expected_examples=5)

    assert result["status"] == "PASS"
    assert result["unique_sound_ids"] == 5
    assert result["unique_exact_media_hashes"] == 5
    assert result["cross_fold_exact_duplicate_hashes"] == 0


def test_partial_run_is_never_certified(tmp_path: Path) -> None:
    run_dir, expected_rows = _build_run(tmp_path)
    run_path = run_dir / "run-metadata.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    run["status"] = "IN_PROGRESS"
    run_path.write_text(json.dumps(run), encoding="utf-8")

    with pytest.raises(ValueError, match="not COMPLETE"):
        validate_corpus(run_dir, expected_rows, expected_examples=5)


def test_exact_duplicate_media_crossing_uploader_folds_fails_closed(tmp_path: Path) -> None:
    run_dir, expected_rows = _build_run(tmp_path, duplicate=True)

    with pytest.raises(ValueError, match="crosses uploader folds"):
        validate_corpus(run_dir, expected_rows, expected_examples=5)
