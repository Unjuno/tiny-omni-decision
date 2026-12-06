import hashlib
import zipfile
from io import BytesIO

import pytest
from PIL import Image

from scripts.audit_vizwiz_train_image_archive import (
    ImageArchiveIntegrityError,
    audit_train_image_archive,
)


def _jpeg(color):
    image = Image.new("RGB", (8, 8), color=color)
    buffer = BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()


def _zip(path, members):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, payload in members:
            archive.writestr(name, payload)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_audit_hashes_and_decodes_exact_train_images_without_extraction(tmp_path):
    first = _jpeg("red")
    second = _jpeg("blue")
    archive = tmp_path / "train.zip"
    digest = _zip(archive, [("one.jpg", first), ("two.jpg", first), ("three.jpg", second)])

    identity, summary = audit_train_image_archive(
        archive,
        {"one.jpg", "two.jpg", "three.jpg"},
        digest,
    )

    assert identity["image_id_to_sha256"]["one.jpg"] == hashlib.sha256(first).hexdigest()
    assert identity["image_id_to_sha256"]["two.jpg"] == hashlib.sha256(first).hexdigest()
    assert summary["exact_duplicate_group_count"] == 1
    assert summary["exact_duplicate_groups"] == [["one.jpg", "two.jpg"]]
    assert summary["pixels_extracted_to_disk"] is False


def test_wrong_archive_hash_fails_closed(tmp_path):
    archive = tmp_path / "train.zip"
    digest = _zip(archive, [("one.jpg", _jpeg("red"))])
    with pytest.raises(ImageArchiveIntegrityError, match="SHA-256"):
        audit_train_image_archive(archive, {"one.jpg"}, "0" * 64)
    assert digest != "0" * 64


def test_missing_members_fail_closed_but_unannotated_members_are_excluded(tmp_path):
    archive = tmp_path / "train.zip"
    digest = _zip(archive, [("one.jpg", _jpeg("red"))])
    with pytest.raises(ImageArchiveIntegrityError, match="missing"):
        audit_train_image_archive(archive, {"one.jpg", "two.jpg"}, digest)

    archive2 = tmp_path / "train-extra.zip"
    digest2 = _zip(
        archive2,
        [("one.jpg", _jpeg("red")), ("VizWiz_train_00023954.jpg", b"not an image")],
    )
    identity, summary = audit_train_image_archive(archive2, {"one.jpg"}, digest2)
    assert set(identity["image_id_to_sha256"]) == {"one.jpg"}
    assert summary["unannotated_archive_member_count"] == 1
    assert summary["unannotated_archive_members"] == [
        "VizWiz_train_00023954.jpg"
    ]
    assert summary["unannotated_archive_members_used"] is False


def test_unsafe_zip_member_path_fails_closed(tmp_path):
    archive = tmp_path / "unsafe.zip"
    digest = _zip(archive, [("../one.jpg", _jpeg("red"))])
    with pytest.raises(ImageArchiveIntegrityError, match="unsafe"):
        audit_train_image_archive(archive, {"one.jpg"}, digest)
