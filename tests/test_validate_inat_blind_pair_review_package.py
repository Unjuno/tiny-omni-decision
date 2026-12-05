import csv
import hashlib
import json
import wave

import pytest
from PIL import Image

from scripts.pretrained_reuse.sanitize_inat_blind_pair_review_package import (
    _audio_decode_summary,
)
from scripts.pretrained_reuse.validate_inat_blind_pair_review_package import (
    validate_package,
)


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_package(tmp_path):
    package = tmp_path / "blind-review-package"
    media = package / "media"
    media.mkdir(parents=True)
    image_path = media / "pair-001.jpg"
    Image.new("RGB", (3, 2), color=(12, 34, 56)).save(image_path, format="JPEG")
    audio_path = media / "pair-001.wav"
    with wave.open(str(audio_path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(8000)
        output.writeframes(b"\x00\x00" * 800)
    rows = []
    for kind, path, content_type in (
        ("photo", image_path, "image/jpeg"),
        ("audio", audio_path, "audio/x-wav"),
    ):
        row = {
            "blind_id": "pair-001",
            "kind": kind,
            "relative_path": f"media/{path.name}",
            "sha256": _hash(path),
            "bytes": path.stat().st_size,
            "content_type": content_type,
            "metadata_stripped": True,
        }
        if kind == "photo":
            row.update({"width": 3, "height": 2, "format": "JPEG"})
        else:
            row.update(
                {
                    "decoded_frames": 1,
                    "sample_rate_hz": 8000,
                    "channels": 1,
                    "decoded_samples": 800,
                    "duration_seconds": 0.1,
                }
            )
        rows.append(row)
    manifest = {
        "format": "inat_blind_review_media_manifest_v1",
        "rows": rows,
        "media_file_count": 2,
        "source_labels_or_ids_included": False,
        "descriptive_metadata_stripped": True,
    }
    (package / "media-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with (package / "reviewer-1.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["blind_id", "image_guess", "audio_guess", "pair_plausible"],
        )
        writer.writeheader()
        writer.writerow({"blind_id": "pair-001"})
    return package, manifest


def test_validates_media_hash_decode_and_blank_reviewer_sheet(tmp_path):
    pytest.importorskip("av")
    package, _manifest = _build_package(tmp_path)
    audio_path = package / "media" / "pair-001.wav"
    manifest = json.loads((package / "media-manifest.json").read_text())
    audio_row = next(row for row in manifest["rows"] if row["kind"] == "audio")
    audio_row.update(_audio_decode_summary(audio_path))
    (package / "media-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    result = validate_package(package)

    assert result["status"] == "PASS"
    assert result["blind_pairs"] == 1
    assert result["decoded_audio_count"] == 1
    assert result["reviewer_sheets"] == ["reviewer-1.csv"]


def test_rejects_source_labels_in_public_manifest(tmp_path):
    package, manifest = _build_package(tmp_path)
    manifest["rows"][0]["taxon_name"] = "secret label"
    (package / "media-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="non-public fields"):
        validate_package(package, decode_media=False)


def test_rejects_media_hash_mismatch(tmp_path):
    package, manifest = _build_package(tmp_path)
    manifest["rows"][0]["sha256"] = "0" * 64
    (package / "media-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_package(package, decode_media=False)


def test_rejects_nonblank_review_answers(tmp_path):
    package, _manifest = _build_package(tmp_path)
    with (package / "reviewer-1.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = list(reader)
    rows[0]["image_guess"] = "Bird"
    with (package / "reviewer-1.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError, match="not blank"):
        validate_package(package, decode_media=False)
