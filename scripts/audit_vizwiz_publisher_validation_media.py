"""Hash official VizWiz validation images and compare them with frozen train media."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from scripts.audit_vizwiz_publisher_validation import (
    PINNED_VALIDATION_JSON_SHA256,
    sha256_file,
)
from scripts.audit_vizwiz_train_image_archive import audit_train_image_archive

VAL_IMAGE_URL = "https://vizwiz.cs.colorado.edu/VizWiz_final/images/val.zip"
VAL_IMAGE_BYTES = 3_488_913_457
VAL_IMAGE_ETAG = '"cff49831-59b08b3044b40"'
PINNED_TRAIN_IMAGE_IDENTITIES_SHA256 = (
    "feda6851aae8fd061803ec1f32476d3a5c58bb9cc96b6e2a295061208b993dba"
)
PINNED_TRAIN_IMAGE_ARCHIVE_SHA256 = (
    "f31d712fe0bd6b136b100b7d5677b0006dcda64704f0b5f7af2f5f1373215d74"
)
PINNED_TRAIN_ANNOTATION_SHA256 = (
    "f0725d0dfa790c48ee27fc3884a2a5d39dd79594da7b40a3a02e0612614ab351"
)


def summarize_media_overlap(
    validation_hashes: dict[str, str], train_hashes: dict[str, str]
) -> dict[str, Any]:
    train_media = set(train_hashes.values())
    validation_media = set(validation_hashes.values())
    repeated_files = sorted(
        filename
        for filename, media_hash in validation_hashes.items()
        if media_hash in train_media
    )
    return {
        "validation_files": len(validation_hashes),
        "validation_unique_media_assets": len(validation_media),
        "validation_files_with_train_media_hash": len(repeated_files),
        "validation_unique_media_hashes_in_train": len(validation_media & train_media),
        "pixels_extracted_to_disk": False,
    }


def audit_validation_media(
    *,
    archive_path: Path,
    receipt_path: Path,
    validation_json_path: Path,
    train_identities_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if (
        receipt.get("source_url") != VAL_IMAGE_URL
        or receipt.get("bytes") != VAL_IMAGE_BYTES
        or receipt.get("etag") != VAL_IMAGE_ETAG
    ):
        raise ValueError("validation image download receipt does not match source pin")
    archive_sha256 = sha256_file(archive_path)
    if archive_sha256 != receipt.get("sha256"):
        raise ValueError("validation image archive hash differs from receipt")
    if sha256_file(validation_json_path) != PINNED_VALIDATION_JSON_SHA256:
        raise ValueError("publisher validation annotation hash mismatch")
    if sha256_file(train_identities_path) != PINNED_TRAIN_IMAGE_IDENTITIES_SHA256:
        raise ValueError("frozen train image identities hash mismatch")

    train_identity = json.loads(train_identities_path.read_text(encoding="utf-8"))
    if (
        train_identity.get("archive_sha256") != PINNED_TRAIN_IMAGE_ARCHIVE_SHA256
        or train_identity.get("annotation_train_json_sha256")
        != PINNED_TRAIN_ANNOTATION_SHA256
    ):
        raise ValueError("frozen train identity manifest provenance mismatch")
    validation_rows = json.loads(validation_json_path.read_text(encoding="utf-8"))
    expected_filenames = {row["image"] for row in validation_rows}
    validation_identity, archive_summary = audit_train_image_archive(
        archive_path,
        expected_filenames,
        receipt["sha256"],
    )
    result = summarize_media_overlap(
        validation_identity["image_id_to_sha256"],
        train_identity["image_id_to_sha256"],
    )
    summary = {
        "source_url": VAL_IMAGE_URL,
        "archive_bytes": receipt["bytes"],
        "archive_etag": receipt["etag"],
        "archive_sha256": archive_sha256,
        "publisher_validation_json_sha256": PINNED_VALIDATION_JSON_SHA256,
        "frozen_train_identity_sha256": PINNED_TRAIN_IMAGE_IDENTITIES_SHA256,
        "validation_unannotated_archive_members": archive_summary[
            "unannotated_archive_member_count"
        ],
        **result,
    }
    validation_identity["publisher_validation_json_sha256"] = (
        PINNED_VALIDATION_JSON_SHA256
    )
    return summary, validation_identity


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--publisher-val-json", type=Path, required=True)
    parser.add_argument("--train-identities-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--identities-output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.identities_output.exists():
        raise FileExistsError("refusing to overwrite media-audit outputs")
    summary, identities = audit_validation_media(
        archive_path=args.archive,
        receipt_path=args.receipt,
        validation_json_path=args.publisher_val_json,
        train_identities_path=args.train_identities_json,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    args.identities_output.parent.mkdir(parents=True, exist_ok=True)
    args.identities_output.write_text(
        json.dumps(identities, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
