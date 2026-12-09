"""Measure object-label support after a conservative person-label filter."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SEED = 17
EXPECTED_HASHES = {
    "sample": "aca63feb72037d361b9a33605bac0c2a0f779fc3725168351cdffb8c108344bd",
    "rights": "0e6f317c32c085bdbfcbf0d38ff857149517065eb041b4a4ba8ee997471350b2",
    "labels": "f9bec2d40b4e12d67c9f726292b5db88285713267fc3dc6496ae72839b2fd9de",
    "classes": "2fa47fb1b87e71c90b9fbee2dc1184eb8c59601bb811ea4424b200653cedff8e",
}
PERSON_CLASS = "Person"
TARGET_CLASSES = (
    "House",
    "Plant",
    "Tree",
    "Vehicle",
    "Clothing",
    "Footwear",
    "Building",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def uploader_split(profile_url: str, *, seed: int = SEED) -> str:
    digest = hashlib.sha256(f"{seed}:{profile_url}".encode()).hexdigest()
    return "validation" if int(digest[:8], 16) % 5 == 0 else "train"


def load_class_descriptions(path: Path) -> dict[str, str]:
    by_name: dict[str, str] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for label_id, name in csv.reader(handle):
            if name in by_name:
                raise ValueError(f"duplicate class description: {name}")
            by_name[name] = label_id
    return by_name


def collect_verified_labels(
    rows: Iterable[dict[str, str]],
    *,
    allowed_image_ids: set[str],
    candidate_label_ids: set[str],
) -> dict[str, dict[str, int]]:
    verified: dict[str, dict[str, int]] = defaultdict(dict)
    for row in rows:
        if row.get("ImageID") not in allowed_image_ids:
            continue
        if row.get("Source") != "verification" or row.get("LabelName") not in candidate_label_ids:
            continue
        confidence_text = row.get("Confidence")
        if confidence_text not in {"0", "1"}:
            raise ValueError("verification confidence must be binary")
        image_id = row["ImageID"]
        label_id = row["LabelName"]
        confidence = int(confidence_text)
        prior = verified[image_id].get(label_id)
        if prior is not None and prior != confidence:
            raise ValueError("conflicting verification labels for one image/class")
        verified[image_id][label_id] = confidence
    return verified


def _empty_counts() -> dict[str, int]:
    return {"positive": 0, "negative": 0, "unique_uploaders": 0}


def summarize_support(
    *,
    sample_records: list[dict[str, Any]],
    rights_rows: list[dict[str, Any]],
    verified: dict[str, dict[str, int]],
    class_ids: dict[str, str],
    person_class_id: str,
) -> dict[str, Any]:
    record_by_id = {record["ImageID"]: record for record in sample_records}
    if len(record_by_id) != len(sample_records):
        raise ValueError("duplicate image ID in frozen sample")
    rights_by_id = {row["ImageID"]: row for row in rights_rows}
    if len(rights_by_id) != len(rights_rows):
        raise ValueError("duplicate image ID in item-rights results")
    if set(record_by_id) != set(rights_by_id):
        raise ValueError("rights results do not cover the frozen sample exactly")
    allowed_ids = {
        image_id
        for image_id, row in rights_by_id.items()
        if row.get("result") == "page_shows_cc_by_2"
    }
    uploader_by_id = {
        image_id: record_by_id[image_id]["AuthorProfileURL"] for image_id in allowed_ids
    }
    if len(set(uploader_by_id.values())) != len(uploader_by_id):
        raise ValueError("rights-eligible cohort is not uploader-disjoint")
    split_by_id = {
        image_id: uploader_split(profile) for image_id, profile in uploader_by_id.items()
    }
    split_images = {
        split: {image_id for image_id in allowed_ids if split_by_id[image_id] == split}
        for split in ("train", "validation")
    }
    person_status = {
        split: {
            "verified_positive": sum(
                verified.get(image_id, {}).get(person_class_id) == 1 for image_id in images
            ),
            "verified_negative": sum(
                verified.get(image_id, {}).get(person_class_id) == 0 for image_id in images
            ),
            "unknown": sum(
                person_class_id not in verified.get(image_id, {}) for image_id in images
            ),
        }
        for split, images in split_images.items()
    }
    result: dict[str, Any] = {
        "rights_eligible_images": len(allowed_ids),
        "rights_eligible_unique_uploaders": len(set(uploader_by_id.values())),
        "split_images": {split: len(ids) for split, ids in split_images.items()},
        "person_label_status": person_status,
        "targets": {},
        "images_with_person_verified_negative_and_all_target_labels": sum(
            person_class_id in verified.get(image_id, {})
            and verified[image_id][person_class_id] == 0
            and all(class_ids[name] in verified[image_id] for name in TARGET_CLASSES)
            for image_id in allowed_ids
        ),
        "positive_pair_cooccurrence_person_filtered": {},
    }
    positive_image_sets: dict[str, set[str]] = {}
    for name in TARGET_CLASSES:
        label_id = class_ids[name]
        counts = {
            split: {
                "all_rights_eligible": _empty_counts(),
                "person_verified_negative": _empty_counts(),
            }
            for split in ("train", "validation")
        }
        uploader_sets: dict[tuple[str, str, int], set[str]] = defaultdict(set)
        for image_id in allowed_ids:
            labels = verified.get(image_id, {})
            if label_id not in labels:
                continue
            split = split_by_id[image_id]
            confidence = labels[label_id]
            for arm in ("all_rights_eligible", "person_verified_negative"):
                if arm == "person_verified_negative" and labels.get(person_class_id) != 0:
                    continue
                count_row = counts[split][arm]
                key = "positive" if confidence == 1 else "negative"
                count_row[key] += 1
                uploader_sets[(split, arm, confidence)].add(uploader_by_id[image_id])
        for split in ("train", "validation"):
            for arm in ("all_rights_eligible", "person_verified_negative"):
                for confidence in (1, 0):
                    counts[split][arm]["unique_uploaders"] = len(
                        uploader_sets[(split, arm, confidence)]
                    )
        positive_image_sets[name] = {
            image_id
            for image_id in allowed_ids
            if verified.get(image_id, {}).get(label_id) == 1
            and verified.get(image_id, {}).get(person_class_id) == 0
        }
        result["targets"][name] = counts
    for index, left in enumerate(TARGET_CLASSES):
        for right in TARGET_CLASSES[index + 1 :]:
            result["positive_pair_cooccurrence_person_filtered"][f"{left}|{right}"] = len(
                positive_image_sets[left] & positive_image_sets[right]
            )
    return result


def run_audit(
    *,
    sample_path: Path,
    rights_path: Path,
    labels_path: Path,
    class_descriptions_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    if output_path.exists():
        raise FileExistsError("output path must be new; prior outputs are never overwritten")
    input_paths = {
        "sample": sample_path,
        "rights": rights_path,
        "labels": labels_path,
        "classes": class_descriptions_path,
    }
    hashes = {key: sha256_file(path) for key, path in input_paths.items()}
    for key, expected in EXPECTED_HASHES.items():
        if hashes[key] != expected:
            raise ValueError(f"pinned {key} input SHA-256 mismatch")

    sample = json.loads(sample_path.read_text(encoding="utf-8"))
    rights = json.loads(rights_path.read_text(encoding="utf-8"))
    sample_records = sample["records"]
    rights_rows = rights["results"]
    if len(sample_records) != 1000 or sample["sample_size"] != 1000:
        raise ValueError("expected the immutable 1,000-image pilot sample")
    descriptions = load_class_descriptions(class_descriptions_path)
    target_class_ids = {name: descriptions[name] for name in TARGET_CLASSES}
    person_class_id = descriptions[PERSON_CLASS]
    candidate_ids = set(target_class_ids.values()) | {person_class_id}
    with labels_path.open(encoding="utf-8", newline="") as handle:
        verified = collect_verified_labels(
            csv.DictReader(handle),
            allowed_image_ids={record["ImageID"] for record in sample_records},
            candidate_label_ids=candidate_ids,
        )
    support = summarize_support(
        sample_records=sample_records,
        rights_rows=rights_rows,
        verified=verified,
        class_ids=target_class_ids,
        person_class_id=person_class_id,
    )
    return {
        "schema_version": 1,
        "id": "open-images-person-excluded-support-20261209",
        "status": "PERSON_NEGATIVE_SUPPORT_COLLAPSE_SCREEN_ONLY",
        "completed_utc": datetime.now(UTC).isoformat(),
        "inputs_sha256": hashes,
        "source": {
            "train_metadata_sha256": (
                "05f3d68dbbb03728d1a37e51479f4f35c062b871e1a6cae8c4cefbe0e0c80ed0"
            ),
            "human_verified_labels_sha256": hashes["labels"],
            "item_rights_screen": (
                "Flickr page displayed CC BY 2.0; not independent legal or privacy clearance"
            ),
        },
        "method": {
            "rights_subset": "only sample rows whose page result is page_shows_cc_by_2",
            "split": "validation iff int(SHA256('17:' + AuthorProfileURL)[:8],16) mod 5 == 0",
            "negative_person_filter": (
                "keep only Source=verification, Person Confidence=0; absent labels are unknown"
            ),
            "class_targets": list(TARGET_CLASSES),
            "source": "Open Images TRAIN human verification labels only",
        },
        "scope": {
            "train_only": True,
            "media_or_pixels_accessed": False,
            "validation_or_test_labels_accessed": False,
            "model_loaded": False,
            "fitting_or_model_evaluation": False,
            "gpu_used": False,
            "privacy_clearance_established": False,
        },
        "results": support,
        "interpretation_limit": (
            "Person-negative labels are a metadata sensitivity filter, not visual privacy or "
            "legal clearance; support is too small for a model-quality claim."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--rights", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--class-descriptions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_audit(
        sample_path=args.sample,
        rights_path=args.rights,
        labels_path=args.labels,
        class_descriptions_path=args.class_descriptions,
        output_path=args.output,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    import argparse

    main()
