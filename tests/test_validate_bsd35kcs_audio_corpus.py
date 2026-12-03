from __future__ import annotations

import hashlib
import json
import struct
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


def _add_container_metadata(data: bytes) -> bytes:
    info = b"INFO" + b"INAM" + struct.pack("<I", 5) + b"title"
    chunk = b"LIST" + struct.pack("<I", len(info)) + info + b"\0"
    return data[:4] + struct.pack("<I", len(data) - 8 + len(chunk)) + data[8:] + chunk


def _build_run(
    tmp_path: Path,
    *,
    duplicate: bool = False,
    container_duplicate: bool = False,
    duration_exclusion: bool = False,
) -> tuple[Path, list[dict[str, str]]]:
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
        for index in range(6)
    ]
    if duplicate or container_duplicate:
        expected_rows[1]["class"] = "ss-u"
    records = []
    file_hashes = []
    exclusions = []
    for index, row in enumerate(expected_rows):
        if duration_exclusion and index == 5:
            exclusions.append(
                {
                    "sound_id": row["sound_id"],
                    "class": row["class"],
                    "license": row["license_id"],
                    "uploader": row["uploader"],
                    "exclusion_reason": "duration_exceeds_30_seconds",
                    "file_bytes": 2_734_444,
                    "file_sha256": "a" * 64,
                    "audio_shape": {
                        "channels": 1,
                        "sample_width_bytes": 2,
                        "sample_rate": 44_100,
                        "duration_seconds": 31.0,
                    },
                }
            )
            continue
        shared_duplicate = (duplicate or container_duplicate) and index in {0, 1}
        data = _wav(audio_dir / f"{row['sound_id']}.wav", 7 if shared_duplicate else index + 1)
        if container_duplicate and index == 1:
            data = _add_container_metadata(data)
            (audio_dir / f"{row['sound_id']}.wav").write_bytes(data)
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
                    "sample_rate": 44_100,
                    "duration_seconds": 1.0,
                },
            }
        )
    manifest = "".join(json.dumps(record, sort_keys=True) + "\n" for record in records).encode()
    (run_dir / "media-manifest.jsonl").write_bytes(manifest)
    exclusion_manifest = "".join(
        json.dumps(record, sort_keys=True) + "\n" for record in exclusions
    ).encode()
    (run_dir / "duration-exclusions.jsonl").write_bytes(exclusion_manifest)
    run = {
        "status": "COMPLETE",
        "non_allowlisted_audio_payload_accessed": False,
        "dcase_evaluation_media_or_labels_accessed": False,
        "model_or_gpu_used": False,
        "media_manifest_sha256": hashlib.sha256(manifest).hexdigest(),
        "selected_examples": 6,
        "completed_examples": len(records),
        "excluded_examples": len(exclusions),
        "processed_examples": len(records) + len(exclusions),
        "selected_ids_sha256": hashlib.sha256(
            "\n".join(sorted(row["sound_id"] for row in expected_rows)).encode()
        ).hexdigest(),
        "payload_sha256_set": hashlib.sha256("\n".join(sorted(file_hashes)).encode()).hexdigest(),
        "decoded_bytes": sum(record["file_bytes"] for record in records),
        "duration_exclusions_sha256": hashlib.sha256(exclusion_manifest).hexdigest(),
    }
    (run_dir / "run-metadata.json").write_text(json.dumps(run), encoding="utf-8")
    return run_dir, expected_rows


def test_completed_corpus_passes_full_manifest_and_audio_integrity_checks(tmp_path: Path) -> None:
    run_dir, expected_rows = _build_run(tmp_path)

    result = validate_corpus(run_dir, expected_rows, expected_examples=6)

    assert result["status"] == "PASS"
    assert result["fit_admission_status"] == "NOT_ADMITTED"
    assert result["unique_sound_ids"] == 6
    assert result["unique_exact_media_hashes"] == 6
    assert result["unique_decoded_audio_identities"] == 6
    assert result["media_identity_nonempty_folds"] == 5
    assert result["cross_fold_exact_duplicate_hashes"] == 0
    assert result["cross_fold_decoded_audio_duplicates"] == 0


def test_partial_run_is_never_certified(tmp_path: Path) -> None:
    run_dir, expected_rows = _build_run(tmp_path)
    run_path = run_dir / "run-metadata.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    run["status"] = "IN_PROGRESS"
    run_path.write_text(json.dumps(run), encoding="utf-8")

    with pytest.raises(ValueError, match="not COMPLETE"):
        validate_corpus(run_dir, expected_rows, expected_examples=6)


def test_explicit_subset_validation_binds_the_exact_id_file_hash(tmp_path: Path) -> None:
    run_dir, expected_rows = _build_run(tmp_path)
    run_path = run_dir / "run-metadata.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    run["selection_policy"] = "explicit_ids"
    run["requested_ids_file_sha256"] = "expected-id-file-hash"
    run_path.write_text(json.dumps(run), encoding="utf-8")

    report = validate_corpus(
        run_dir,
        expected_rows,
        expected_examples=6,
        validation_scope="explicit_id_subset",
        expected_ids_file_sha256="expected-id-file-hash",
    )

    assert report["status"] == "PASS"
    assert report["validation_scope"] == "explicit_id_subset"
    with pytest.raises(ValueError, match="does not match the acquisition input"):
        validate_corpus(
            run_dir,
            expected_rows,
            expected_examples=6,
            validation_scope="explicit_id_subset",
            expected_ids_file_sha256="wrong-id-file-hash",
        )


def test_exact_duplicate_media_from_different_uploaders_is_kept_in_one_split_group(
    tmp_path: Path,
) -> None:
    run_dir, expected_rows = _build_run(tmp_path, duplicate=True)

    result = validate_corpus(run_dir, expected_rows, expected_examples=6)

    assert result["status"] == "PASS"
    assert result["fit_admission_status"] == "NOT_ADMITTED"
    assert result["unique_exact_media_hashes"] == 5
    assert result["unique_decoded_audio_identities"] == 5
    assert result["within_fold_exact_duplicate_hashes"] == 1
    assert result["within_fold_decoded_duplicate_audio_groups"] == 1
    assert result["cross_class_duplicate_exact_media_groups"] == 1
    assert result["cross_class_duplicate_decoded_audio_groups"] == 1
    assert result["cross_fold_exact_duplicate_hashes"] == 0
    assert result["cross_fold_decoded_audio_duplicates"] == 0
    assert result["media_identity_nonempty_folds"] == 5


def test_container_only_wav_difference_is_grouped_by_decoded_audio(tmp_path: Path) -> None:
    run_dir, expected_rows = _build_run(tmp_path, container_duplicate=True)

    result = validate_corpus(run_dir, expected_rows, expected_examples=6)

    assert result["status"] == "PASS"
    assert result["unique_exact_media_hashes"] == 6
    assert result["within_fold_exact_duplicate_hashes"] == 0
    assert result["unique_decoded_audio_identities"] == 5
    assert result["within_fold_decoded_duplicate_audio_groups"] == 1
    assert result["cross_class_duplicate_decoded_audio_groups"] == 1
    assert result["cross_fold_decoded_audio_duplicates"] == 0


def test_duration_exclusions_are_explicit_and_remain_outside_training_media(
    tmp_path: Path,
) -> None:
    run_dir, expected_rows = _build_run(tmp_path, duration_exclusion=True)

    result = validate_corpus(run_dir, expected_rows, expected_examples=6)

    assert result["status"] == "PASS"
    assert result["examples"] == 5
    assert result["duration_excluded_examples"] == 1
    assert result["duration_exclusion_class_counts"] == {"fx-a": 1}
