"""Metadata-only Open Images class coverage screen with author-grouped splits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

HUMAN_SOURCES = {"verification", "crowdsource-verification"}
ALLOWED_DECLARED_LICENSES = {
    "https://creativecommons.org/licenses/by/2.0/",
    "https://creativecommons.org/licenses/by/4.0/",
    "https://creativecommons.org/publicdomain/zero/1.0/",
}
TARGET_CLASS_NAMES = {
    "person",
    "car",
    "bicycle",
    "dog",
    "cat",
    "apple",
    "banana",
    "chair",
    "bottle",
    "laptop",
    "mobile phone",
    "bus",
    "traffic light",
    "truck",
    "tree",
    "ball",
}


def _split(author: str, seed: int) -> str:
    digest = hashlib.sha256(f"{seed}:{author}".encode()).digest()
    return "validation" if int.from_bytes(digest[:8], "big") % 5 == 0 else "train"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def audit(
    train_metadata: Path,
    official_validation_metadata: Path,
    human_labels: Path,
    class_descriptions: Path,
    *,
    seed: int = 17,
    target_class_names: set[str] | None = None,
) -> dict[str, Any]:
    targets = {name.casefold() for name in (target_class_names or TARGET_CLASS_NAMES)}
    class_names: dict[str, str] = {}
    with class_descriptions.open(encoding="utf-8", newline="") as handle:
        for label_id, name in csv.reader(handle):
            if name.strip().casefold() in targets:
                class_names[label_id] = name.strip()
    selected_names = {name.casefold() for name in class_names.values()}

    images: dict[str, tuple[str, str, str, str]] = {}
    authors: set[str] = set()
    md5_counts: Counter[str] = Counter()
    license_counts: Counter[str] = Counter()
    with train_metadata.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"ImageID", "License", "AuthorProfileURL", "OriginalMD5"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{train_metadata} missing columns: {sorted(required)}")
        for row in reader:
            image_id = row["ImageID"].strip().lower()
            author = row["AuthorProfileURL"].strip()
            md5 = row["OriginalMD5"].strip()
            license_uri = row["License"].strip()
            if image_id in images:
                raise ValueError(f"duplicate ImageID in train metadata: {image_id}")
            images[image_id] = (
                author,
                md5,
                license_uri,
                _split(author, seed) if author else "unassigned",
            )
            if author:
                authors.add(author)
            if md5:
                md5_counts[md5] += 1
            license_counts[license_uri or "UNKNOWN"] += 1

    official_validation_authors: set[str] = set()
    official_validation_image_ids: set[str] = set()
    official_validation_md5s: set[str] = set()
    validation_rows = 0
    with official_validation_metadata.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"ImageID", "AuthorProfileURL", "OriginalMD5"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{official_validation_metadata} missing columns: {sorted(required)}")
        for row in reader:
            validation_rows += 1
            author = row["AuthorProfileURL"].strip()
            image_id = row["ImageID"].strip().lower()
            md5 = row["OriginalMD5"].strip()
            if author:
                official_validation_authors.add(author)
            if image_id:
                official_validation_image_ids.add(image_id)
            if md5:
                official_validation_md5s.add(md5)
    overlapping_authors = authors & official_validation_authors
    overlapping_image_ids = set(images) & official_validation_image_ids
    overlapping_md5s = set(md5_counts) & official_validation_md5s

    # Bit 0 and bit 1 encode the explicit human confidence values 0 and 1.
    votes: dict[tuple[str, str], int] = {}
    selected_label_rows = joined_label_rows = 0
    with human_labels.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"ImageID", "Source", "LabelName", "Confidence"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{human_labels} missing columns: {sorted(required)}")
        for row in reader:
            source = row["Source"].strip().casefold()
            label_id = row["LabelName"].strip()
            if source not in HUMAN_SOURCES or label_id not in class_names:
                continue
            try:
                confidence = float(row["Confidence"])
            except ValueError:
                continue
            if confidence not in (0.0, 1.0):
                continue
            selected_label_rows += 1
            image_id = row["ImageID"].strip().lower()
            if image_id not in images:
                continue
            joined_label_rows += 1
            bit = 1 << int(confidence)
            key = (image_id, label_id)
            votes[key] = votes.get(key, 0) | bit

    cells: dict[str, dict[str, Any]] = {}
    for label_id, display_name in class_names.items():
        cells[label_id] = {
            "display_name": display_name,
            "train_positive_images": 0,
            "train_negative_images": 0,
            "validation_positive_images": 0,
            "validation_negative_images": 0,
            "train_positive_authors": set(),
            "train_negative_authors": set(),
            "validation_positive_authors": set(),
            "validation_negative_authors": set(),
        }
    conflicting_pairs = 0
    excluded_author_overlap_pairs = 0
    excluded_duplicate_md5_pairs = 0
    excluded_cross_split_identity_pairs = 0
    excluded_license_pairs = 0
    eligible_pairs = 0
    for (image_id, label_id), vote_bits in votes.items():
        if vote_bits == 3:
            conflicting_pairs += 1
            continue
        author, md5, license_uri, split = images[image_id]
        if author in overlapping_authors:
            excluded_author_overlap_pairs += 1
            continue
        if image_id in official_validation_image_ids or (md5 and md5 in official_validation_md5s):
            excluded_cross_split_identity_pairs += 1
            continue
        if md5 and md5_counts[md5] > 1:
            excluded_duplicate_md5_pairs += 1
            continue
        if license_uri not in ALLOWED_DECLARED_LICENSES:
            excluded_license_pairs += 1
            continue
        if not author or split not in {"train", "validation"}:
            continue
        polarity = "positive" if vote_bits == 2 else "negative"
        entry = cells[label_id]
        entry[f"{split}_{polarity}_images"] += 1
        entry[f"{split}_{polarity}_authors"].add(author)
        eligible_pairs += 1

    for entry in cells.values():
        for key in list(entry):
            if key.endswith("_authors"):
                entry[key] = len(entry[key])

    input_files = {
        "train_metadata": train_metadata,
        "official_validation_metadata": official_validation_metadata,
        "human_labels": human_labels,
        "class_descriptions": class_descriptions,
    }
    metadata = {
        "train_metadata_rows": len(images),
        "train_unique_authors": len(authors),
        "official_validation_metadata_rows": validation_rows,
        "official_validation_unique_authors": len(official_validation_authors),
        "official_train_validation_author_overlap": len(overlapping_authors),
        "official_train_validation_image_id_overlap": len(overlapping_image_ids),
        "official_train_validation_original_md5_overlap": len(overlapping_md5s),
        "overlapping_authors_excluded_from_candidate_counts": len(overlapping_authors),
        "train_license_counts": dict(sorted(license_counts.items())),
        "train_declared_allowed_license_rows": sum(
            v for k, v in license_counts.items() if k in ALLOWED_DECLARED_LICENSES
        ),
        "nonempty_original_md5_rows": sum(md5_counts.values()),
        "train_duplicate_original_md5_groups": sum(v > 1 for v in md5_counts.values()),
        "train_rows_in_duplicate_original_md5_groups": sum(v for v in md5_counts.values() if v > 1),
        "selected_human_binary_label_rows": selected_label_rows,
        "selected_label_rows_joined_to_train_metadata": joined_label_rows,
        "selected_image_label_pairs": len(votes),
        "conflicting_human_vote_pairs_excluded": conflicting_pairs,
        "image_label_pairs_excluded_for_official_author_overlap": excluded_author_overlap_pairs,
        "image_label_pairs_excluded_for_duplicate_md5": excluded_duplicate_md5_pairs,
        "image_label_pairs_excluded_for_cross_split_media_identity": (
            excluded_cross_split_identity_pairs
        ),
        "image_label_pairs_excluded_for_license": excluded_license_pairs,
        "eligible_image_label_pairs": eligible_pairs,
        "available_target_classes": len(selected_names),
        "unavailable_requested_class_names": sorted(targets - selected_names),
    }
    return {
        "schema_version": 1,
        "dataset": (
            "Open Images V7 human image-level labels joined to official train image metadata"
        ),
        "seed": seed,
        "split_policy": (
            "SHA256(seed:AuthorProfileURL) mod 5; hold out 20% of author groups from "
            "train metadata; exclude authors also present in official validation metadata"
        ),
        "input_files": {
            key: {"path": str(path), "bytes": path.stat().st_size, "sha256": _sha256(path)}
            for key, path in input_files.items()
        },
        "metadata": metadata,
        "class_counts": {class_names[key]: value for key, value in sorted(cells.items())},
        "limitations": [
            "Publisher metadata does not warrant each image's license; image rights remain "
            "unverified, so this audit does not admit media for model training.",
            "No image pixels, official validation labels, publisher test files, or sealed-audit "
            "data were accessed.",
            "Missing labels are not treated as negatives; only explicit human confidence "
            "0/1 votes are counted.",
            "OriginalMD5 checks exact publisher-provided hashes only; perceptual/normalized "
            "content overlap is not checked.",
            "Image-level presence labels support only a narrow class-presence Decision task, "
            "not general visual reasoning or multimodal fusion.",
            "The 15 available class names were selected for a metadata volume screen; no model "
            "accuracy or task quality is inferred.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-metadata", type=Path, required=True)
    parser.add_argument("--official-validation-metadata", type=Path, required=True)
    parser.add_argument("--human-labels", type=Path, required=True)
    parser.add_argument("--class-descriptions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    result = audit(
        args.train_metadata,
        args.official_validation_metadata,
        args.human_labels,
        args.class_descriptions,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(result["metadata"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
