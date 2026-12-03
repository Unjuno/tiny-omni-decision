import hashlib
import io

import pytest
from PIL import Image

import scripts.download_inaturalist_cc0_bird_media as downloader
from scripts.download_inaturalist_cc0_bird_media import (
    _decode_and_strip,
    download_one,
    medium_url,
    validate_splits,
)


def _row(split: str, observation: str, photo: str, group: str) -> dict:
    return {
        "source": "inaturalist",
        "split": split,
        "observation_id": observation,
        "taxon_id": 1,
        "label": "bird",
        "observation_license": "cc0",
        "photo_id": photo,
        "photo_license": "cc0",
        "photo_url": f"https://inaturalist-open-data.s3.amazonaws.com/photos/{photo}/square.jpg",
        "observer_group_sha256": group,
    }


def test_medium_url_is_derived_only_for_matching_https_photo_identity():
    row = _row("train", "obs-1", "1234", "group-a")
    assert medium_url(row).endswith("/photos/1234/medium.jpg")
    row["photo_url"] = "https://example.test/photos/1234/square.jpg"
    with pytest.raises(ValueError, match="expected CC0"):
        medium_url(row)


def test_png_photo_urls_are_supported_without_changing_asset_identity():
    row = _row("train", "obs-1", "1234", "group-a")
    row["photo_url"] = (
        "https://inaturalist-open-data.s3.amazonaws.com/photos/1234/square.png"
    )
    assert medium_url(row).endswith("/photos/1234/medium.png")
    row["photo_url"] = "https://inaturalist-open-data.s3.amazonaws.com/photos/5678/square.jpg"
    with pytest.raises(ValueError, match="expected CC0"):
        medium_url(row)


def test_split_gate_rejects_shared_observer_photo_or_missing_cc0():
    train = [_row("train", "obs-1", "1234", "group-a")]
    validation = [_row("validation", "obs-2", "5678", "group-b")]
    validate_splits(train, validation)

    validation[0]["observer_group_sha256"] = "group-a"
    with pytest.raises(ValueError, match="observer_group_sha256 overlap"):
        validate_splits(train, validation)
    validation[0]["observer_group_sha256"] = "group-b"
    validation[0]["photo_id"] = "1234"
    validation[0]["photo_url"] = train[0]["photo_url"]
    with pytest.raises(ValueError, match="photo_id overlap"):
        validate_splits(train, validation)
    validation[0]["photo_id"] = "5678"
    validation[0]["photo_url"] = (
        "https://inaturalist-open-data.s3.amazonaws.com/photos/5678/square.jpg"
    )
    validation[0]["photo_license"] = "cc-by"
    with pytest.raises(ValueError, match="explicitly be CC0"):
        validate_splits(train, validation)


def test_image_normalization_applies_orientation_and_strips_exif(tmp_path):
    source = tmp_path / "source.jpg"
    image = Image.new("RGB", (80, 40), color=(10, 20, 30))
    exif = Image.Exif()
    exif[274] = 6
    image.save(source, exif=exif)

    normalized, metadata = _decode_and_strip(source)
    destination = tmp_path / "clean.png"
    normalized.save(destination, format="PNG")

    assert normalized.size == (40, 80)
    assert metadata["width"] == 40
    assert metadata["height"] == 80
    with Image.open(destination) as saved:
        assert not saved.getexif()
        digest = hashlib.sha256(
            f"RGB:{saved.width}x{saved.height}:".encode() + saved.tobytes()
        ).hexdigest()
    assert digest == metadata["normalized_rgb_sha256"]


def test_png_response_is_normalized_and_saved(monkeypatch, tmp_path):
    stream = io.BytesIO()
    Image.new("RGB", (40, 40), color=(12, 34, 56)).save(stream, format="PNG")
    payload = stream.getvalue()

    class Headers:
        @staticmethod
        def get_content_type():
            return "image/png"

        @staticmethod
        def get(_name):
            return str(len(payload))

    class Response:
        headers = Headers()

        @staticmethod
        def geturl():
            return "https://inaturalist-open-data.s3.amazonaws.com/photos/1234/medium.png"

        def __enter__(self):
            self._read = False
            return self

        @staticmethod
        def __exit__(*args):
            return False

        def read(self, _size):
            if self._read:
                return b""
            self._read = True
            return payload

    class Opener:
        @staticmethod
        def open(request, timeout):
            assert request.get_header("Accept") == "image/jpeg, image/png"
            assert timeout == 45
            return Response()

    monkeypatch.setattr(downloader, "build_opener", lambda *_args: Opener())
    result = download_one(_row("train", "obs-1", "1234", "group-a"), tmp_path / "train")

    assert result["status"] == "saved"
    assert result["decoded_format"] == "PNG"
    assert result["exif_stripped"] is True
    assert (tmp_path / "train" / "1234.png").is_file()

def test_medium_url_preserves_uppercase_jpg_suffix():
    row = _row("train", "obs-1", "1234", "group-a")
    row["photo_url"] = (
        "https://inaturalist-open-data.s3.amazonaws.com/photos/1234/square.JPG"
    )
    assert medium_url(row).endswith("/photos/1234/medium.JPG")
