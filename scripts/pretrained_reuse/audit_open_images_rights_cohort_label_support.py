"""Measure TRAIN label support in the fixed Open Images rights pilot."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

LABELS_SHA256 = "f9bec2d40b4e12d67c9f726292b5db88285713267fc3dc6496ae72839b2fd9de"
RIGHTS_SHA256 = "dd23146cfac88015a0d447a077ebecdcbac48547a3e286c8e1872958a19ac58d"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(rights_path: Path, labels_path: Path) -> dict[str, Any]:
    rights_hash = _sha256(rights_path)
    labels_hash = _sha256(labels_path)
    if rights_hash != RIGHTS_SHA256 or labels_hash != LABELS_SHA256:
        raise ValueError("rights summary or TRAIN labels do not match pinned inputs")

    rights = json.loads(rights_path.read_text(encoding="utf-8"))
    if (
        rights.get("id") != "open-images-train-rights-pilot-100-20261208"
        or rights.get("media_downloaded") is not False
        or rights.get("fit_admitted") is not False
    ):
        raise ValueError("unexpected rights cohort or media/fitting scope")
    rows = rights.get("results")
    if not isinstance(rows, list) or len(rows) != 100:
        raise ValueError("expected the frozen 100-record rights pilot")
    image_ids = [row.get("ImageID") for row in rows]
    if any(not isinstance(image_id, str) or not image_id for image_id in image_ids):
        raise ValueError("rights cohort must contain nonempty image IDs")
    if len(set(image_ids)) != 100:
        raise ValueError("duplicate image IDs in rights cohort")
    license_ids = {row["ImageID"] for row in rows if row.get("result") == "page_shows_cc_by_2"}
    if len(license_ids) != 82:
        raise ValueError("expected exactly 82 pages displaying CC BY 2.0")

    class_counts: dict[str, Counter[int]] = defaultdict(Counter)
    seen_pairs: set[tuple[str, str]] = set()
    verified_rows = 0
    licensed_images_with_labels: set[str] = set()
    with labels_path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["ImageID", "Source", "LabelName", "Confidence"]:
            raise ValueError("unexpected human-verified TRAIN label schema")
        for row in reader:
            image_id = row["ImageID"]
            if image_id not in license_ids or row["Source"] != "verification":
                continue
            label = row["LabelName"]
            pair = (image_id, label)
            if pair in seen_pairs:
                raise ValueError("duplicate verified image/class label")
            seen_pairs.add(pair)
            confidence = int(row["Confidence"])
            if confidence not in (0, 1):
                raise ValueError("expected binary human-verification confidence")
            class_counts[label][confidence] += 1
            verified_rows += 1
            licensed_images_with_labels.add(image_id)

    class_sides = [counts for counts in class_counts.values()]
    both_sides = sum(bool(counts[0] and counts[1]) for counts in class_sides)
    thresholds = {
        str(minimum_per_side): sum(
            counts[0] >= minimum_per_side and counts[1] >= minimum_per_side
            for counts in class_sides
        )
        for minimum_per_side in (5, 10, 25, 50)
    }
    two_split_floor = sum(counts[0] >= 10 and counts[1] >= 10 for counts in class_sides)
    return {
        "schema_version": 1,
        "id": "open-images-rights-cohort-label-support-100-20261208",
        "status": "PILOT_DATA_SUPPORT_INSUFFICIENT_FOR_TASK_COHORT",
        "inputs": {
            "rights_summary_sha256": rights_hash,
            "human_verified_train_labels_sha256": labels_hash,
            "rights_summary_id": rights["id"],
        },
        "scope": {
            "rights_pilot_rows": 100,
            "pages_displaying_cc_by_2": len(license_ids),
            "nonmatching_or_unresolved_pages": len(image_ids) - len(license_ids),
            "train_source_only": True,
            "label_source_only": "verification",
            "pixels_or_media_accessed": False,
            "validation_or_test_accessed": False,
            "fitting_or_model_evaluation": False,
        },
        "label_support": {
            "licensed_candidate_images_with_at_least_one_verified_label": len(
                licensed_images_with_labels
            ),
            "verified_image_class_rows": verified_rows,
            "classes_with_positive_and_negative_support": both_sides,
            "classes_meeting_minimum_positive_and_negative_image_counts": thresholds,
            "classes_supporting_5_pos_and_5_neg_per_split_in_two_splits": two_split_floor,
        },
        "limitations": [
            "The 82 page-displayed licenses are not legal clearance or proof of "
            "uploader authority.",
            "The 100-row cohort is a rights coverage pilot, not a representative task sample.",
            "Missing Open Images labels must not be treated as verified negatives.",
            "No class has enough support for even five positive and five negative "
            "images in each of two disjoint splits.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rights-summary", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.rights_summary, args.labels)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
