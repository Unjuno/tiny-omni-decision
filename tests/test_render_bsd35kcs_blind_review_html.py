import csv
import hashlib
import json
import wave

import pytest

from scripts.pretrained_reuse import render_bsd35kcs_blind_review_html as renderer
from scripts.pretrained_reuse.score_bsd35kcs_blind_label_review import (
    REQUIRED_RESPONSE_FIELDS,
    SAMPLE_ID_ORDER_SHA256,
)


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _build_package(tmp_path, monkeypatch):
    package = tmp_path / "public-review-package"
    audio_dir = package / "audio"
    audio_dir.mkdir(parents=True)
    ids = [f"clip-{index:016x}" for index in range(453)]
    audio_hashes = []
    for index, blind_id in enumerate(ids):
        path = audio_dir / f"{blind_id}.wav"
        with wave.open(str(path), "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(8000)
            output.writeframes((index % 32768).to_bytes(2, "little") * 16)
        audio_hashes.append(_hash(path.read_bytes()))

    labels = list(renderer.REVIEWER_FIELDS)
    assert set(labels) == REQUIRED_RESPONSE_FIELDS
    orders = {"1": ids, "2": list(reversed(ids))}
    order_hashes = {
        reviewer: _hash("\n".join(order).encode("utf-8"))
        for reviewer, order in orders.items()
    }
    codes = [
        "m-sp", "m-si", "m-m", "is-p", "is-s", "is-w", "is-k", "is-e",
        "sp-s", "sp-c", "sp-p", "fx-o", "fx-v", "fx-m", "fx-h", "fx-a",
        "fx-n", "fx-ex", "fx-el", "ss-n", "ss-i", "ss-u", "ss-s",
    ]
    instructions = (
        "BSD35k-CS blinded audio label review\n\n"
        + "\n".join(f"{code} — Category: description\nExamples: sample" for code in codes)
        + "\nValid judgments: " + ", ".join(codes + ["AMBIGUOUS_OR_OTHER"]) + "\n"
    )
    (package / "instructions.txt").write_text(instructions, encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "study_id": "bsd35kcs-blind-label-review-v1",
        "status": "BLINDED_REVIEW_PACKAGE_NOT_YET_REVIEWED",
        "sample_count": 457,
        "reviewable_count": 453,
        "duration_excluded_count": 4,
        "sample_id_order_sha256": SAMPLE_ID_ORDER_SHA256,
        "source_media_manifest_sha256": "source-media-manifest-hash",
        "validation_scope": "explicit_id_subset",
        "corpus_validation": "PASS_WITH_EXPLICIT_DURATION_EXCLUSIONS",
        "reviewer_order_sha256": order_hashes,
        "audio_sha256_set": _hash("\n".join(sorted(audio_hashes)).encode("utf-8")),
        "source_labels_or_ids_included": False,
        "reviewed_examples_reserved_from_fitting": True,
        "sealed_evaluation_accessed": False,
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    (package / "package-manifest.json").write_bytes(manifest_bytes)
    monkeypatch.setattr(renderer, "EXPECTED_REVIEW_PACKAGE_MANIFEST_SHA256", _hash(manifest_bytes))
    monkeypatch.setattr(
        renderer,
        "EXPECTED_REVIEW_INSTRUCTIONS_SHA256",
        _hash((package / "instructions.txt").read_bytes()),
    )

    for reviewer, order in orders.items():
        with (package / f"reviewer-{reviewer}.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=renderer.REVIEWER_FIELDS)
            writer.writeheader()
            for blind_id in order:
                writer.writerow(
                    {
                        "blind_id": blind_id,
                        "audio_file": f"audio/{blind_id}.wav",
                        "judgment": "",
                        "confidence_1_to_5": "",
                        "ambiguous_reason": "",
                        "notes": "",
                    }
                )
    return package


def test_renders_two_independent_pages_without_copying_or_leaking_labels(tmp_path, monkeypatch):
    package = _build_package(tmp_path, monkeypatch)
    original_manifest_hash = _hash((package / "package-manifest.json").read_bytes())
    output = tmp_path / "review-ui"

    receipt = renderer.render_review_pages(package, output)

    assert receipt["status"] == "PASS"
    assert receipt["fit_admission_status"] == "NOT_ADMITTED"
    assert receipt["reviewable_count"] == 453
    assert receipt["duration_excluded_count"] == 4
    assert receipt["restricted_key_accessed"] is False
    assert receipt["source_labels_or_ids_included"] is False
    assert receipt["external_requests"] == 0
    assert not (output / "audio").exists()
    assert _hash((package / "package-manifest.json").read_bytes()) == original_manifest_hash
    for reviewer in (1, 2):
        html = (output / f"reviewer-{reviewer}.html").read_text(encoding="utf-8")
        assert "../public-review-package/audio/clip-" in html
        assert "AMBIGUOUS_OR_OTHER" in html
        assert "reviewer-${reviewer}-completed.csv" in html
        assert "https://" not in html
        assert "source_class" not in html
        assert "uploader" not in html
        assert "restricted-key" not in html


def test_rejects_nonblank_sheet_and_tampered_audio(tmp_path, monkeypatch):
    package = _build_package(tmp_path, monkeypatch)
    sheet = package / "reviewer-1.csv"
    with sheet.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = list(reader)
    rows[0]["judgment"] = "fx-a"
    with sheet.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="no longer blank"):
        renderer.validate_public_package(package)

    package = _build_package(tmp_path / "second", monkeypatch)
    audio = next((package / "audio").glob("*.wav"))
    audio.write_bytes(audio.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="RIFF size mismatch|hashes differ"):
        renderer.validate_public_package(package)


def test_refuses_existing_output_directory(tmp_path, monkeypatch):
    package = _build_package(tmp_path, monkeypatch)
    output = tmp_path / "review-ui"
    output.mkdir()

    with pytest.raises(FileExistsError, match="refusing existing output"):
        renderer.render_review_pages(package, output)


def test_inline_json_cannot_end_script_element():
    serialized = renderer._script_json({"audio": "</script><script>bad()</script>"})

    assert "</script>" not in serialized
    assert "\\u003c/script\\u003e" in serialized


def test_rejects_metadata_capable_riff_chunks(tmp_path):
    path = tmp_path / "metadata.wav"
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(8000)
        output.writeframes(b"\x00\x00" * 16)
    original = path.read_bytes()
    metadata = b"LIST" + (8).to_bytes(4, "little") + b"INFOINAM"
    payload = original + metadata
    path.write_bytes(payload[:4] + (len(payload) - 8).to_bytes(4, "little") + payload[8:])

    with pytest.raises(ValueError, match="metadata-capable"):
        renderer._validate_blind_wav_chunks(path)
