"""Audit whether explicit Open Images labels support single-target choices."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

HUMAN_SOURCES = {"verification", "crowdsource-verification"}
ALLOWED_LICENSES = {
    "https://creativecommons.org/licenses/by/2.0/",
    "https://creativecommons.org/licenses/by/4.0/",
    "https://creativecommons.org/publicdomain/zero/1.0/",
}
TARGET_NAMES = {
    "apple",
    "traffic light",
    "bicycle",
    "bus",
    "laptop",
    "person",
    "chair",
    "cat",
    "bottle",
    "mobile phone",
    "tree",
    "truck",
    "banana",
    "dog",
    "car",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _split(author: str, seed: int) -> str:
    digest = hashlib.sha256(f"{seed}:{author}".encode()).digest()
    return "validation" if int.from_bytes(digest[:8], "big") % 5 == 0 else "train"


def audit(
    train_metadata: Path,
    official_validation_metadata: Path,
    human_labels: Path,
    class_descriptions: Path,
    *,
    seed: int = 17,
) -> dict[str, Any]:
    name_to_id: dict[str, str] = {}
    with class_descriptions.open(encoding="utf-8", newline="") as handle:
        for class_id, name in csv.reader(handle):
            if name.strip().casefold() in TARGET_NAMES:
                name_to_id[name.strip().casefold()] = class_id.strip()
    ordered_names = sorted(name_to_id)
    class_ids = {name_to_id[name]: i for i, name in enumerate(ordered_names)}

    images: dict[str, tuple[str, str, str, str]] = {}
    md5_counts: Counter[str] = Counter()
    authors: set[str] = set()
    with train_metadata.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            image_id = row["ImageID"].strip().lower()
            author, md5, license_uri = (
                row["AuthorProfileURL"].strip(),
                row["OriginalMD5"].strip(),
                row["License"].strip(),
            )
            if image_id in images:
                raise ValueError(f"duplicate train ImageID: {image_id}")
            images[image_id] = (author, md5, license_uri, _split(author, seed) if author else "")
            if author:
                authors.add(author)
            if md5:
                md5_counts[md5] += 1

    val_authors: set[str] = set()
    val_ids: set[str] = set()
    val_md5s: set[str] = set()
    with official_validation_metadata.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            author = row["AuthorProfileURL"].strip()
            image_id = row["ImageID"].strip().lower()
            md5 = row["OriginalMD5"].strip()
            if author:
                val_authors.add(author)
            if image_id:
                val_ids.add(image_id)
            if md5:
                val_md5s.add(md5)
    overlap_authors = authors & val_authors

    # 0 means unobserved, 1 means explicit human negative, 2 means positive,
    # and 3 is a conflict. Missing annotations never become negative labels.
    states: dict[str, dict[str, int]] = {}
    label_rows = 0
    with human_labels.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["Source"].strip().casefold() not in HUMAN_SOURCES:
                continue
            class_id = row["LabelName"].strip()
            if class_id not in class_ids:
                continue
            try:
                confidence = float(row["Confidence"])
            except ValueError:
                continue
            if confidence not in (0.0, 1.0):
                continue
            image_id = row["ImageID"].strip().lower()
            if image_id not in images:
                continue
            label_rows += 1
            values = states.setdefault(image_id, {})
            values[class_id] = values.get(class_id, 0) | (1 << int(confidence))

    eligible: dict[str, tuple[str, dict[str, int]]] = {}
    conflicts = 0
    for image_id, votes in states.items():
        author, md5, license_uri, split = images[image_id]
        if (
            not author
            or not split
            or author in overlap_authors
            or image_id in val_ids
            or (md5 and md5 in val_md5s)
            or (md5 and md5_counts[md5] > 1)
            or license_uri not in ALLOWED_LICENSES
        ):
            continue
        if any(value == 3 for value in votes.values()):
            conflicts += sum(value == 3 for value in votes.values())
            continue
        eligible[image_id] = (split, votes)

    summary: dict[str, dict[str, int]] = {}
    id_to_name = {class_id: name for name, class_id in name_to_id.items()}
    for split in ("train", "validation"):
        complete = 0
        choice_images = 0
        candidate_choice_sets = 0
        positive_image_counts: Counter[str] = Counter()
        choice_set_counts: Counter[str] = Counter()
        complete_author_sets: set[str] = set()
        for image_id, (image_split, votes) in eligible.items():
            if image_split != split:
                continue
            observed = {cid: value for cid, value in votes.items() if value in (1, 2)}
            if len(observed) == len(class_ids):
                complete += 1
            positives = [cid for cid, value in observed.items() if value == 2]
            negatives = [cid for cid, value in observed.items() if value == 1]
            if positives and len(negatives) >= 3:
                choice_images += 1
                options_per_positive = math.comb(len(negatives), 3)
                candidate_choice_sets += len(positives) * options_per_positive
                for positive_id in positives:
                    positive_name = id_to_name[positive_id]
                    positive_image_counts[positive_name] += 1
                    choice_set_counts[positive_name] += options_per_positive
                complete_author_sets.add(images[image_id][0])
        summary[split] = {
            "eligible_images_with_any_selected_human_labels": sum(
                image_split == split for image_split, _ in eligible.values()
            ),
            "images_with_all_15_explicit_nonconflicting_labels": complete,
            "images_supporting_one_positive_plus_three_explicit_negative_choices": choice_images,
            "possible_four_choice_sets_one_positive_three_verified_negatives": (
                candidate_choice_sets
            ),
            "authors_contributing_four_choice_images": len(complete_author_sets),
            "supporting_image_count_by_answer_class": dict(sorted(positive_image_counts.items())),
            "possible_choice_set_count_by_answer_class": dict(sorted(choice_set_counts.items())),
        }

    return {
        "schema_version": 1,
        "dataset": "Open Images V7 selected human image-level class labels",
        "seed": seed,
        "split_policy": (
            "SHA256(seed:AuthorProfileURL) mod 5; exclude all train authors found in "
            "official validation metadata"
        ),
        "selected_classes": ordered_names,
        "input_files": {
            "train_metadata": {
                "bytes": train_metadata.stat().st_size,
                "sha256": _sha256(train_metadata),
            },
            "official_validation_metadata": {
                "bytes": official_validation_metadata.stat().st_size,
                "sha256": _sha256(official_validation_metadata),
            },
            "human_labels": {"bytes": human_labels.stat().st_size, "sha256": _sha256(human_labels)},
            "class_descriptions": {
                "bytes": class_descriptions.stat().st_size,
                "sha256": _sha256(class_descriptions),
            },
        },
        "counts": {
            "train_images": len(images),
            "train_authors": len(authors),
            "official_validation_authors": len(val_authors),
            "overlapping_authors_excluded": len(overlap_authors),
            "official_validation_image_id_overlaps": len(set(images) & val_ids),
            "official_validation_originalmd5_overlaps": len(set(md5_counts) & val_md5s),
            "human_label_rows_joined": label_rows,
            "eligible_images_with_selected_labels": len(eligible),
            "conflicting_image_class_pairs_excluded": conflicts,
        },
        "four_choice_coverage": summary,
        "limitations": [
            "Metadata-only; no image pixels or publisher test labels were read.",
            "A four-choice example requires explicit human labels for all selected classes "
            "on the same image; missing labels are not negatives.",
            "An author-disjoint metadata split does not prove perceptual or underlying-source "
            "independence.",
            "Publisher metadata license does not warrant per-image rights; no media is "
            "admitted for training.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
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
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
