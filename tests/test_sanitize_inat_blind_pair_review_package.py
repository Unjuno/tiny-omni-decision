import csv
import hashlib
import json
import wave

import pytest
from PIL import Image

pytest.importorskip("av")
import av

from scripts.pretrained_reuse.sanitize_inat_blind_pair_review_package import (
    _packet_digest,
    sanitize_package,
)
from scripts.pretrained_reuse.validate_inat_blind_pair_review_package import (
    validate_package,
)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_tagged_wav(path):
    plain = path.with_name("plain.wav")
    with wave.open(str(plain), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(8000)
        output.writeframes(b"\x00\x00" * 800)
    with av.open(str(plain)) as input_container:
        input_stream = input_container.streams.audio[0]
        with av.open(str(path), mode="w") as output_container:
            output_container.metadata["title"] = "hidden label should be stripped"
            output_stream = output_container.add_stream_from_template(input_stream)
            for packet in input_container.demux(input_stream):
                if packet.dts is not None:
                    packet.stream = output_stream
                    output_container.mux(packet)
    plain.unlink()


def _make_source_package(tmp_path):
    package = tmp_path / "source-package"
    media = package / "media"
    media.mkdir(parents=True)
    image_path = media / "pair-001.jpg"
    image = Image.new("RGB", (3, 2), (20, 40, 60))
    exif = Image.Exif()
    exif[306] = "2026:12:05 12:00:00"
    image.save(image_path, exif=exif)
    audio_path = media / "pair-001.wav"
    _write_tagged_wav(audio_path)
    rows = []
    for kind, path, content_type in (
        ("photo", image_path, "image/jpeg"),
        ("audio", audio_path, "audio/x-wav"),
    ):
        rows.append(
            {
                "blind_id": "pair-001",
                "kind": kind,
                "relative_path": f"media/{path.name}",
                "sha256": _sha(path),
                "bytes": path.stat().st_size,
                "content_type": content_type,
            }
        )
    (package / "media-manifest.json").write_text(
        json.dumps(
            {
                "format": "inat_blind_review_media_manifest_v1",
                "selection_seed": 17,
                "rows": rows,
                "media_file_count": 2,
                "total_bytes": sum(row["bytes"] for row in rows),
                "source_labels_or_ids_included": False,
            }
        ),
        encoding="utf-8",
    )
    (package / "review-instructions-ja.md").write_text("Blind review", encoding="utf-8")
    with (package / "reviewer-1.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["blind_id", "image_guess", "audio_guess"])
        writer.writeheader()
        writer.writerow({"blind_id": "pair-001"})
    return package, image_path, audio_path


def test_sanitization_preserves_raw_media_pixels_and_encoded_audio(tmp_path):
    source, original_image, original_audio = _make_source_package(tmp_path)
    output = tmp_path / "sanitized-package"
    restricted = tmp_path / "restricted"
    original_packet_hash, original_packet_count = _packet_digest(original_audio)
    original_audio_hash = _sha(original_audio)
    original_image_hash = _sha(original_image)

    result = sanitize_package(source, output, restricted)

    assert result["status"] == "PASS"
    assert _sha(original_image) == original_image_hash
    assert _sha(original_audio) == original_audio_hash
    receipt = json.loads((restricted / "sanitization-receipt.json").read_text())
    audio_receipt = next(row for row in receipt["rows"] if row["kind"] == "audio")
    assert audio_receipt["encoded_packet_payload_sha256"] == original_packet_hash
    assert audio_receipt["encoded_packet_count"] == original_packet_count
    assert "title" not in {
        key.lower() for key in audio_receipt["remaining_generic_metadata_keys"]
    }
    assert (restricted / "raw-media" / original_image.name).is_file()
    assert (restricted / "raw-media" / original_audio.name).is_file()

    validated = validate_package(output)
    assert validated["status"] == "PASS"
    assert validated["blind_pairs"] == 1
