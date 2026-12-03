from __future__ import annotations

import hashlib
import json
import struct
import wave
from pathlib import Path

import pytest

from scripts.pretrained_reuse import build_bsd35kcs_blind_review_package as package


def _wav(path: Path, value: int) -> str:
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(8_000)
        audio.writeframes((value.to_bytes(2, "little", signed=True)) * 800)
    original = path.read_bytes()
    title = f"private-title-{value}".encode() + b"\0"
    info = b"INFO" + b"INAM" + struct.pack("<I", len(title)) + title
    if len(title) % 2:
        info += b"\0"
    list_chunk = b"LIST" + struct.pack("<I", len(info)) + info
    path.write_bytes(
        original[:4]
        + struct.pack("<I", len(original) - 8 + len(list_chunk))
        + original[8:]
        + list_chunk
    )
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _riff_chunks(path: Path) -> list[tuple[bytes, bytes]]:
    data = path.read_bytes()
    assert data[:4] == b"RIFF" and data[8:12] == b"WAVE"
    limit = struct.unpack_from("<I", data, 4)[0] + 8
    chunks = []
    cursor = 12
    while cursor < limit:
        chunk_id = data[cursor : cursor + 4]
        size = struct.unpack_from("<I", data, cursor + 4)[0]
        start = cursor + 8
        chunks.append((chunk_id, data[start : start + size]))
        cursor = start + size + (size % 2)
    assert cursor == limit
    return chunks


def _fixture(tmp_path: Path, *, status: str = "COMPLETE") -> dict[str, Path | list[dict[str, str]]]:
    run_dir = tmp_path / "corpus"
    audio_dir = run_dir / "audio"
    audio_dir.mkdir(parents=True)
    selected = [
        {"sound_id": "s1", "class": "fx-a", "uploader": "u1"},
        {"sound_id": "s2", "class": "is-p", "uploader": "u2"},
    ]
    records = []
    for index, row in enumerate(selected, start=1):
        media_path = audio_dir / f"{row['sound_id']}.wav"
        digest = _wav(media_path, index)
        records.append(
            {
                "sound_id": row["sound_id"],
                "relative_path": f"audio/{row['sound_id']}.wav",
                "class": row["class"],
                "uploader": row["uploader"],
                "file_sha256": digest,
            }
        )
    manifest_bytes = ("".join(json.dumps(row, sort_keys=True) + "\n" for row in records)).encode()
    (run_dir / "media-manifest.jsonl").write_bytes(manifest_bytes)
    (run_dir / "run-metadata.json").write_text(
        json.dumps(
            {
                "status": status,
                "media_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                "completed_examples": 2,
            }
        ),
        encoding="utf-8",
    )
    validation_path = tmp_path / "validation.json"
    validation_path.write_text(
        json.dumps(
            {
                "status": "PASS",
                "media_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                "unique_sound_ids": 2,
            }
        ),
        encoding="utf-8",
    )
    selection_path = tmp_path / "selection.json"
    selection_bytes = json.dumps(
        {"selected_count": 2, "selected": selected}, sort_keys=True
    ).encode()
    selection_path.write_bytes(selection_bytes)
    selection_id_hash = hashlib.sha256(b"s1\ns2\n").hexdigest()
    selection_set_hash = hashlib.sha256(b"s1\ns2").hexdigest()
    metadata_zip = tmp_path / "unused-metadata.zip"
    metadata_zip.write_bytes(b"fixture")
    return {
        "run_dir": run_dir,
        "validation_path": validation_path,
        "selection_path": selection_path,
        "selection_sha": hashlib.sha256(selection_bytes).hexdigest(),
        "selection_id_hash": selection_id_hash,
        "selection_set_hash": selection_set_hash,
        "metadata_zip": metadata_zip,
        "selected": selected,
    }


def _build(tmp_path: Path, fixture: dict[str, object], **overrides: object) -> dict[str, object]:
    reviewer_path = tmp_path / "review-package"
    key_path = tmp_path / "restricted" / "key.json"
    args: dict[str, object] = {
        "run_dir": fixture["run_dir"],
        "validation_report_path": fixture["validation_path"],
        "selection_path": fixture["selection_path"],
        "metadata_zip": fixture["metadata_zip"],
        "reviewer_package_path": reviewer_path,
        "restricted_key_path": key_path,
        "expected_selection_sha256": fixture["selection_sha"],
    }
    args.update(overrides)
    return package.build_review_package(**args)  # type: ignore[arg-type]


@pytest.mark.parametrize("validation_scope", ["full_candidate_corpus", "explicit_id_subset"])
def test_builds_separate_blind_reviewer_package_and_restricted_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    validation_scope: str,
) -> None:
    fixture = _fixture(tmp_path)
    if validation_scope == "explicit_id_subset":
        validation_path = Path(fixture["validation_path"])
        validation = json.loads(validation_path.read_text(encoding="utf-8"))
        validation["validation_scope"] = validation_scope
        validation_path.write_text(json.dumps(validation), encoding="utf-8")
        run_path = Path(fixture["run_dir"]) / "run-metadata.json"
        run = json.loads(run_path.read_text(encoding="utf-8"))
        run["selection_policy"] = "explicit_ids"
        run["selected_ids_sha256"] = fixture["selection_set_hash"]
        run_path.write_text(json.dumps(run), encoding="utf-8")
    monkeypatch.setattr(package, "SAMPLE_COUNT", 2)
    monkeypatch.setattr(package, "SAMPLE_ID_ORDER_SHA256", fixture["selection_id_hash"])
    monkeypatch.setattr(
        package,
        "_read_taxonomy",
        lambda _path: [
            {
                "class_key": "fx-a",
                "top_level": "Sound effects",
                "second_level": "Animal",
                "description": "An animal sound event.",
                "examples": "",
            },
            {
                "class_key": "is-p",
                "top_level": "Instrument samples",
                "second_level": "Percussion",
                "description": "A percussive instrument sample.",
                "examples": "",
            },
        ],
    )

    result = _build(tmp_path, fixture)

    reviewer_dir = Path(result["reviewer_package"])
    key_path = Path(result["restricted_key"])
    assert result["status"] == "PASS"
    assert len(list((reviewer_dir / "audio").glob("*.wav"))) == 2
    built_manifest = json.loads(
        (reviewer_dir / "package-manifest.json").read_text(encoding="utf-8")
    )
    assert built_manifest["schema_version"] == 2
    assert built_manifest["audio_metadata_policy"] == (
        "RIFF fmt and data chunks only; all other chunks removed"
    )
    assert (reviewer_dir / "reviewer-1.csv").is_file()
    assert (reviewer_dir / "reviewer-2.csv").is_file()
    public_files = [path for path in reviewer_dir.rglob("*") if path.is_file()]
    for path in public_files:
        if path.suffix.lower() != ".wav":
            content = path.read_text(encoding="utf-8")
            assert "s1" not in content and "s2" not in content
            assert '"source_class"' not in content
            assert "u1" not in content and "u2" not in content
    key = json.loads(key_path.read_text(encoding="utf-8"))
    assert {row["sound_id"] for row in key["rows"]} == {"s1", "s2"}
    assert {row["source_class"] for row in key["rows"]} == {"fx-a", "is-p"}
    assert key_path.parent != reviewer_dir


def test_blind_audio_strips_riff_info_but_preserves_format_and_pcm_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _fixture(tmp_path)
    monkeypatch.setattr(package, "SAMPLE_COUNT", 2)
    monkeypatch.setattr(package, "SAMPLE_ID_ORDER_SHA256", fixture["selection_id_hash"])
    monkeypatch.setattr(
        package,
        "_read_taxonomy",
        lambda _path: [
            {
                "class_key": "fx-a",
                "top_level": "Sound effects",
                "second_level": "Animal",
                "description": "An animal sound event.",
                "examples": "",
            },
            {
                "class_key": "is-p",
                "top_level": "Instrument samples",
                "second_level": "Percussion",
                "description": "A percussive instrument sample.",
                "examples": "",
            },
        ],
    )

    result = _build(tmp_path, fixture)

    reviewer_dir = Path(result["reviewer_package"])
    key = json.loads(Path(result["restricted_key"]).read_text(encoding="utf-8"))
    row = next(row for row in key["rows"] if row["sound_id"] == "s1")
    source_chunks = _riff_chunks(Path(fixture["run_dir"]) / "audio" / "s1.wav")
    review_path = reviewer_dir / "audio" / f"{row['blind_id']}.wav"
    review_chunks = _riff_chunks(review_path)

    assert [chunk_id for chunk_id, _ in review_chunks] == [b"fmt ", b"data"]
    assert dict(source_chunks)[b"fmt "] == dict(review_chunks)[b"fmt "]
    assert dict(source_chunks)[b"data"] == dict(review_chunks)[b"data"]
    assert hashlib.sha256(review_path.read_bytes()).hexdigest() == row["file_sha256"]


def test_explicit_subset_receipt_must_bind_exact_review_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _fixture(tmp_path)
    monkeypatch.setattr(package, "SAMPLE_COUNT", 2)
    monkeypatch.setattr(package, "SAMPLE_ID_ORDER_SHA256", fixture["selection_id_hash"])
    validation_path = Path(fixture["validation_path"])
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    validation["validation_scope"] = "explicit_id_subset"
    validation_path.write_text(json.dumps(validation), encoding="utf-8")
    run_path = Path(fixture["run_dir"]) / "run-metadata.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    run["selection_policy"] = "explicit_ids"
    run["selected_ids_sha256"] = "wrong"
    run_path.write_text(json.dumps(run), encoding="utf-8")

    with pytest.raises(ValueError, match="does not match the complete frozen review sample"):
        _build(tmp_path, fixture)


def test_keeps_duration_exclusion_explicit_without_replacing_frozen_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _fixture(tmp_path)
    monkeypatch.setattr(package, "SAMPLE_COUNT", 2)
    monkeypatch.setattr(package, "SAMPLE_ID_ORDER_SHA256", fixture["selection_id_hash"])
    monkeypatch.setattr(
        package,
        "_read_taxonomy",
        lambda _path: [
            {
                "class_key": "fx-a",
                "top_level": "Sound effects",
                "second_level": "Animal",
                "description": "An animal sound event.",
                "examples": "",
            },
            {
                "class_key": "is-p",
                "top_level": "Instrument samples",
                "second_level": "Percussion",
                "description": "A percussive instrument sample.",
                "examples": "",
            },
        ],
    )
    run_dir = Path(fixture["run_dir"])
    (run_dir / "audio" / "s2.wav").unlink()
    media = [
        {
            "sound_id": "s1",
            "relative_path": "audio/s1.wav",
            "class": "fx-a",
            "uploader": "u1",
            "file_sha256": hashlib.sha256((run_dir / "audio" / "s1.wav").read_bytes()).hexdigest(),
        }
    ]
    manifest = (json.dumps(media[0], sort_keys=True) + "\n").encode()
    (run_dir / "media-manifest.jsonl").write_bytes(manifest)
    exclusion = {
        "sound_id": "s2",
        "class": "is-p",
        "uploader": "u2",
        "exclusion_reason": "duration_exceeds_30_seconds",
    }
    exclusion_bytes = (json.dumps(exclusion, sort_keys=True) + "\n").encode()
    (run_dir / "duration-exclusions.jsonl").write_bytes(exclusion_bytes)
    run_path = run_dir / "run-metadata.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    run.update(
        {
            "media_manifest_sha256": hashlib.sha256(manifest).hexdigest(),
            "completed_examples": 1,
            "excluded_examples": 1,
            "duration_exclusions_sha256": hashlib.sha256(exclusion_bytes).hexdigest(),
            "selection_policy": "explicit_ids",
            "selected_ids_sha256": fixture["selection_set_hash"],
        }
    )
    run_path.write_text(json.dumps(run), encoding="utf-8")
    validation_path = Path(fixture["validation_path"])
    validation_path.write_text(
        json.dumps(
            {
                "status": "PASS",
                "validation_scope": "explicit_id_subset",
                "media_manifest_sha256": hashlib.sha256(manifest).hexdigest(),
                "unique_sound_ids": 1,
                "duration_excluded_examples": 1,
            }
        ),
        encoding="utf-8",
    )

    result = _build(tmp_path, fixture)

    assert result["sample_count"] == 2
    assert result["reviewable_count"] == 1
    assert result["duration_excluded_count"] == 1
    package_dir = Path(result["reviewer_package"])
    manifest = json.loads((package_dir / "package-manifest.json").read_text(encoding="utf-8"))
    assert manifest["reviewable_count"] == 1
    assert manifest["duration_excluded_count"] == 1
    assert len(list((package_dir / "audio").glob("*.wav"))) == 1
    key = json.loads(Path(result["restricted_key"]).read_text(encoding="utf-8"))
    excluded_row = next(row for row in key["rows"] if row["sound_id"] == "s2")
    assert excluded_row["review_status"] == "excluded_duration"
    assert "blind_id" not in excluded_row


def test_partial_acquisition_fails_before_creating_any_output(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path, status="IN_PROGRESS")

    with pytest.raises(ValueError, match="not COMPLETE"):
        _build(tmp_path, fixture)

    assert not (tmp_path / "review-package").exists()
    assert not (tmp_path / "restricted" / "key.json").exists()


def test_validation_receipt_must_match_completed_corpus(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    Path(fixture["validation_path"]).write_text(
        json.dumps({"status": "PASS", "media_manifest_sha256": "wrong", "unique_sound_ids": 2}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="different media manifest"):
        _build(tmp_path, fixture)


def test_existing_output_is_never_overwritten(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    output = tmp_path / "review-package"
    output.mkdir()

    with pytest.raises(FileExistsError, match="must be new"):
        _build(tmp_path, fixture)

    assert output.is_dir()

