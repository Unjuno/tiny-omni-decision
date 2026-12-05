import hashlib
import json
import wave

import pytest
from PIL import Image

from scripts.pretrained_reuse.render_inat_blind_pair_review_html import (
    _script_json,
    render_review_pages,
)


def _write_package(tmp_path):
    package = tmp_path / "blind-review-package"
    media = package / "media"
    media.mkdir(parents=True)
    photo = media / "pair-001.png"
    Image.new("RGB", (2, 3), (10, 20, 30)).save(photo)
    audio = media / "pair-001.wav"
    with wave.open(str(audio), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(8000)
        output.writeframes(b"\x00\x00" * 16)
    rows = [
        {
            "blind_id": "pair-001",
            "kind": "photo",
            "relative_path": "media/pair-001.png",
            "sha256": hashlib.sha256(photo.read_bytes()).hexdigest(),
            "bytes": photo.stat().st_size,
            "content_type": "image/png",
            "width": 2,
            "height": 3,
            "format": "PNG",
            "metadata_stripped": True,
        },
        {
            "blind_id": "pair-001",
            "kind": "audio",
            "relative_path": "media/pair-001.wav",
            "sha256": hashlib.sha256(audio.read_bytes()).hexdigest(),
            "bytes": audio.stat().st_size,
            "content_type": "audio/x-wav",
            "decoded_frames": 1,
            "sample_rate_hz": 8000,
            "channels": 1,
            "decoded_samples": 16,
            "duration_seconds": 0.002,
            "metadata_stripped": True,
        },
    ]
    manifest = {
        "format": "inat_blind_review_media_manifest_v1",
        "rows": rows,
        "media_file_count": len(rows),
        "source_labels_or_ids_included": False,
        "descriptive_metadata_stripped": True,
    }
    (package / "media-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return package


def test_renders_two_offline_staged_pages_without_source_labels(tmp_path):
    package = _write_package(tmp_path)

    result = render_review_pages(package)

    assert result["status"] == "PASS"
    assert result["blind_pairs"] == 1
    assert result["external_requests"] == 0
    assert result["restricted_key_accessed"] is False
    pages = [package / "reviewer-1.html", package / "reviewer-2.html"]
    assert all(page.is_file() for page in pages)
    for page in pages:
        html = page.read_text(encoding="utf-8")
        assert "media/pair-001.png" in html
        assert "media/pair-001.wav" in html
        assert "image_guess" in html and "audio_guess" in html
        assert "pair_plausible" in html and "confidence_1_to_5" in html
        assert "https://" not in html
        assert "taxon_name" not in html and "observer_group" not in html
        assert "reviewer-${reviewer}-completed.csv" in html
    html = pages[0].read_text(encoding="utf-8")
    assert html.index('state.stage === 1') < html.index('state.stage === 2')


def test_refuses_to_overwrite_existing_reviewer_page(tmp_path):
    package = _write_package(tmp_path)
    render_review_pages(package)

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        render_review_pages(package)


def test_inline_json_cannot_close_its_script_element():
    serialized = _script_json({"media": "</script><script>bad()</script>"})

    assert "</script>" not in serialized
    assert "\\u003c/script\\u003e" in serialized
