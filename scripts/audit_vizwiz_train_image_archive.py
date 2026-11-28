"""Verify the pinned VizWiz train image archive and emit exact-media identities."""

from __future__ import annotations

import argparse
import hashlib
import json
import posixpath
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from scripts.audit_vizwiz_train_annotations import load_train_json
from scripts.download_vizwiz_train_images import (
    IMAGE_ARCHIVE_BYTES,
    IMAGE_ARCHIVE_ETAG,
    IMAGE_ARCHIVE_URL,
)

MAX_IMAGE_BYTES = 100 * 1024**2

class ImageArchiveIntegrityError(RuntimeError):
    """Raised when archive members are unsafe, incomplete, or invalid images."""


@dataclass(frozen=True)
class ImageIdentity:
    filename: str
    sha256: str
    bytes: int
    width: int
    height: int


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_train_image_archive(
    archive_path: Path,
    expected_filenames: set[str],
    expected_archive_sha256: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read each train image from ZIP without extracting or exposing pixels."""
    actual_archive_sha256 = _sha256_file(archive_path)
    if actual_archive_sha256 != expected_archive_sha256:
        raise ImageArchiveIntegrityError("archive SHA-256 differs from download receipt")

    identities: dict[str, ImageIdentity] = {}
    raw_paths: set[str] = set()
    unlisted_members: set[str] = set()
    try:
        archive = zipfile.ZipFile(archive_path)
    except (OSError, zipfile.BadZipFile) as error:
        raise ImageArchiveIntegrityError("cannot open image ZIP") from error

    with archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            path = info.filename
            normalized = posixpath.normpath(path)
            if (
                normalized != path
                or path.startswith("/")
                or "\\" in path
                or normalized == ".."
                or normalized.startswith("../")
            ):
                raise ImageArchiveIntegrityError("archive contains an unsafe member path")
            filename = posixpath.basename(path)
            if path in raw_paths:
                raise ImageArchiveIntegrityError("archive contains duplicate member names")
            raw_paths.add(path)
            if filename not in expected_filenames:
                unlisted_members.add(path)
                continue
            if filename in identities:
                raise ImageArchiveIntegrityError("archive contains duplicate member names")
            if info.file_size <= 0 or info.file_size > MAX_IMAGE_BYTES:
                raise ImageArchiveIntegrityError("archive member size is outside the allowed range")

            digest = hashlib.sha256()
            payload = bytearray()
            try:
                with archive.open(info, "r") as source:
                    while block := source.read(1 << 20):
                        digest.update(block)
                        payload.extend(block)
                with Image.open(BytesIO(payload)) as image:
                    if image.format != "JPEG":
                        raise ImageArchiveIntegrityError("train member is not a JPEG image")
                    image.load()
                    width, height = image.size
            except (
                OSError,
                RuntimeError,
                Image.DecompressionBombError,
                UnidentifiedImageError,
                zipfile.BadZipFile,
            ) as error:
                raise ImageArchiveIntegrityError(
                    f"train image failed CRC or JPEG decode: {filename}"
                ) from error
            identities[filename] = ImageIdentity(
                filename=filename,
                sha256=digest.hexdigest(),
                bytes=len(payload),
                width=width,
                height=height,
            )

    missing = expected_filenames - identities.keys()
    if unlisted_members or missing:
        details = []
        if unlisted_members:
            names = ", ".join(sorted(unlisted_members)[:10])
            details.append(f"unlisted members ({len(unlisted_members)}): {names}")
        if missing:
            names = ", ".join(sorted(missing)[:10])
            details.append(f"missing train images ({len(missing)}): {names}")
        raise ImageArchiveIntegrityError("archive member set differs: " + "; ".join(details))
    if len(identities) != len(expected_filenames):
        raise ImageArchiveIntegrityError("archive member count differs from annotations")

    hashes: dict[str, list[str]] = defaultdict(list)
    for filename, identity in identities.items():
        hashes[identity.sha256].append(filename)
    duplicate_groups = [sorted(names) for names in hashes.values() if len(names) > 1]
    duplicate_groups.sort(key=lambda names: names[0])

    identity_manifest = {
        "schema_version": 1,
        "archive_sha256": actual_archive_sha256,
        "identity_kind": "exact JPEG file-byte SHA-256",
        "image_id_to_sha256": {
            filename: identities[filename].sha256 for filename in sorted(identities)
        },
        "dimensions": {
            filename: [identities[filename].width, identities[filename].height]
            for filename in sorted(identities)
        },
    }
    summary = {
        "schema_version": 1,
        "archive_sha256": actual_archive_sha256,
        "expected_train_images": len(expected_filenames),
        "decoded_train_images": len(identities),
        "corrupt_or_missing_images": 0,
        "exact_duplicate_group_count": len(duplicate_groups),
        "images_in_exact_duplicate_groups": sum(map(len, duplicate_groups)),
        "exact_duplicate_groups": duplicate_groups,
        "pixels_extracted_to_disk": False,
        "publisher_validation_or_test_images_used": False,
    }
    return identity_manifest, summary


def audit_from_receipt(
    archive_path: Path,
    train_json: Path,
    download_receipt: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    rows, annotation_sha256 = load_train_json(train_json)
    receipt = json.loads(download_receipt.read_text(encoding="utf-8"))
    if (
        receipt.get("source_url") != IMAGE_ARCHIVE_URL
        or receipt.get("etag") != IMAGE_ARCHIVE_ETAG
        or receipt.get("bytes") != IMAGE_ARCHIVE_BYTES
        or Path(receipt.get("path", "")).resolve() != archive_path.resolve()
    ):
        raise ImageArchiveIntegrityError("download receipt does not match the archive pin/path")
    if receipt.get("bytes") != archive_path.stat().st_size:
        raise ImageArchiveIntegrityError("archive size differs from download receipt")
    names = [row["image"] for row in rows]
    if any(not isinstance(name, str) or not name for name in names):
        raise ImageArchiveIntegrityError("train annotations contain invalid image names")
    if len(set(names)) != len(names):
        raise ImageArchiveIntegrityError("train annotations repeat an image name")
    identity, summary = audit_train_image_archive(
        archive_path,
        set(names),
        receipt["sha256"],
    )
    identity["annotation_train_json_sha256"] = annotation_sha256
    summary["annotation_train_json_sha256"] = annotation_sha256
    return identity, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--train-json", type=Path, required=True)
    parser.add_argument("--download-receipt", type=Path, required=True)
    parser.add_argument("--identity-output", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, required=True)
    args = parser.parse_args()
    if args.identity_output.exists() or args.summary_output.exists():
        parser.error("output exists; use a fresh audit attempt path")
    identity, summary = audit_from_receipt(
        args.archive,
        args.train_json,
        args.download_receipt,
    )
    for path, value in (
        (args.identity_output, identity),
        (args.summary_output, summary),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
