from __future__ import annotations

import csv
import hashlib
import json
import struct
import wave
from pathlib import Path

import pytest

from scripts.pretrained_reuse.sanitize_bsd35kcs_blind_review_package import (
    sanitize_review_package,
)


def _wav(path: Path) -> str:
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(8_000)
        audio.writeframes(b"\x01\x00" * 24)
    original = path.read_bytes()
    title = b"private-title\0"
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


def _fixture(tmp_path: Path) -> tuple[Path, Path, str]:
    package = tmp_path / "package"
    audio = package / "audio"
    audio.mkdir(parents=True)
    blind_id = "clip-0123456789abcdef"
    source_hash = _wav(audio / f"{blind_id}.wav")
    (package / "instructions.txt").write_text("Listen.", encoding="utf-8")
    (package / "taxonomy.txt").write_text("A class.", encoding="utf-8")
    (package / "reviewer-1.csv").write_text(
        "blind_id,audio_file,judgment,confidence_1_to_5,ambiguous_reason,notes\n"
        f"{blind_id},audio/{blind_id}.wav,,,,\n",
        encoding="utf-8",
    )
    (package / "reviewer-2.csv").write_bytes((package / "reviewer-1.csv").read_bytes())
    manifest = {
        "schema_version": 1,
        "study_id": "fixture-review-v1",
        "status": "BLINDED_REVIEW_PACKAGE_NOT_YET_REVIEWED",
        "source_labels_or_ids_included": False,
        "audio_sha256_set": hashlib.sha256(source_hash.encode()).hexdigest(),
    }
    (package / "package-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    key_path = tmp_path / "key.json"
    key_path.write_text(
        json.dumps(
            {
                "status": "RESTRICTED_KEY_KEEP_SEPARATE_FROM_REVIEWERS",
                "rows": [
                    {
                        "blind_id": blind_id,
                        "file_sha256": source_hash,
                        "source_class": "private-label",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return package, key_path, source_hash


def test_sanitizer_copies_package_and_updates_key_without_overwriting_inputs(
    tmp_path: Path,
) -> None:
    package, key_path, source_hash = _fixture(tmp_path)
    before = (package / "audio" / "clip-0123456789abcdef.wav").read_bytes()
    output_package = tmp_path / "safe-package"
    output_key = tmp_path / "restricted-safe" / "key.json"

    result = sanitize_review_package(
        package_dir=package,
        restricted_key_path=key_path,
        output_package_dir=output_package,
        output_restricted_key_path=output_key,
    )

    clean_path = output_package / "audio" / "clip-0123456789abcdef.wav"
    clean = clean_path.read_bytes()
    assert clean[:4] == b"RIFF" and clean[8:12] == b"WAVE"
    cursor = 12
    chunk_ids = []
    while cursor < len(clean):
        chunk_id = clean[cursor : cursor + 4]
        size = struct.unpack_from("<I", clean, cursor + 4)[0]
        chunk_ids.append(chunk_id)
        cursor += 8 + size + (size % 2)
    assert chunk_ids == [b"fmt ", b"data"]
    updated_key = json.loads(output_key.read_text(encoding="utf-8"))
    row = updated_key["rows"][0]
    assert row["source_file_sha256"] == source_hash
    assert row["file_sha256"] == hashlib.sha256(clean).hexdigest()
    assert json.loads((output_package / "package-manifest.json").read_text())[
        "audio_metadata_policy"
    ]
    assert (package / "audio" / clean_path.name).read_bytes() == before
    assert json.loads(key_path.read_text(encoding="utf-8"))["rows"][0]["file_sha256"] == source_hash
    assert result["status"] == "PASS"


def test_sanitizer_refuses_any_package_with_submitted_reviewer_responses(
    tmp_path: Path,
) -> None:
    package, key_path, _ = _fixture(tmp_path)
    with (package / "reviewer-1.csv").open("a", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["clip-0123456789abcdef", "audio/clip-0123456789abcdef.wav", "x", 4, "", ""]
        )

    with pytest.raises(ValueError, match="submitted responses"):
        sanitize_review_package(
            package_dir=package,
            restricted_key_path=key_path,
            output_package_dir=tmp_path / "safe-package",
            output_restricted_key_path=tmp_path / "safe-key.json",
        )
