"""Aggregate the frozen Open Images TRAIN rights pilot and verified-label support."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PRIOR_RIGHTS_SHA256 = "dd23146cfac88015a0d447a077ebecdcbac48547a3e286c8e1872958a19ac58d"
SAMPLE_SHA256 = "aca63feb72037d361b9a33605bac0c2a0f779fc3725168351cdffb8c108344bd"
INCREMENTAL_SAMPLE_SHA256 = "4f1aca8b9944f0b2056e2e9f9d2de84893fbcdce2c502a0efe5c9555dff16f94"
INCREMENTAL_RESULTS_SHA256 = "8866db3cab508bacf376fb627c98147e06d22074483b761dcf971da804947120"
LABELS_SHA256 = "f9bec2d40b4e12d67c9f726292b5db88285713267fc3dc6496ae72839b2fd9de"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _unique_ids(records: list[dict[str, Any]], key: str) -> list[str]:
    values = [row.get(key) for row in records]
    if any(not isinstance(value, str) or not value for value in values):
        raise ValueError(f"records require nonempty {key}")
    if len(set(values)) != len(values):
        raise ValueError(f"duplicate {key}")
    return values


def audit(
    prior_rights: dict[str, Any],
    full_sample: dict[str, Any],
    incremental_sample: dict[str, Any],
    incremental_results: list[dict[str, Any]],
    labels_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return an aggregate and label-support screen; never admits data for fitting."""
    if prior_rights.get("id") != "open-images-train-rights-pilot-100-20261208":
        raise ValueError("unexpected frozen 100-row prior pilot")
    if (
        prior_rights.get("media_downloaded") is not False
        or prior_rights.get("fit_admitted") is not False
    ):
        raise ValueError("prior pilot must remain metadata-only and not admitted")
    prior_rows = prior_rights.get("results")
    rows = full_sample.get("records")
    tail = incremental_sample.get("records")
    if not isinstance(prior_rows, list) or len(prior_rows) != 100:
        raise ValueError("expected exactly 100 prior rights results")
    if full_sample.get("seed") != 17 or full_sample.get("sample_size") != 1000:
        raise ValueError("expected the frozen seed-17 1000-row sample")
    if full_sample.get("media_downloaded") is not False:
        raise ValueError("sample must attest that media was not downloaded")
    if incremental_sample.get("seed") != 17 or incremental_sample.get("sample_size") != 900:
        raise ValueError("expected the frozen seed-17 incremental 900-row sample")
    if incremental_sample.get("media_downloaded") is not False:
        raise ValueError("incremental sample must attest that media was not downloaded")
    if len(rows) != 1000 or len(tail) != 900:
        raise ValueError("sample row counts do not match declared sizes")
    ids = _unique_ids(rows, "ImageID")
    groups = _unique_ids(rows, "AuthorProfileURL")
    tail_ids = _unique_ids(tail, "ImageID")
    if set(ids[:100]) != {row.get("ImageID") for row in prior_rows}:
        raise ValueError("first 100 selected IDs do not match the frozen prior pilot")
    if ids[100:] != tail_ids:
        raise ValueError("incremental 900 are not the exact tail of the frozen 1000 sample")
    if len(incremental_results) != 900:
        raise ValueError("expected exactly 900 incremental page results")
    result_ids = _unique_ids(incremental_results, "ImageID")
    if set(result_ids) != set(tail_ids):
        raise ValueError("incremental page results do not exactly match the sample tail")

    by_id = {row["ImageID"]: row for row in [*prior_rows, *incremental_results]}
    if len(by_id) != 1000:
        raise ValueError("combined rights results must cover exactly 1000 unique images")
    page_counts = Counter(row.get("result", "unknown") for row in by_id.values())
    if sum(page_counts.values()) != 1000:
        raise ValueError("page result categories do not sum to the frozen sample size")
    group_by_image = {row["ImageID"]: row["AuthorProfileURL"] for row in rows}
    candidate_ids = {key for key, row in by_id.items() if row.get("result") == "page_shows_cc_by_2"}

    support: dict[str, dict[str, Counter[int]]] = defaultdict(
        lambda: {"train": Counter(), "validation": Counter()}
    )
    seen: set[tuple[str, str]] = set()
    labeled_images: set[str] = set()
    with labels_path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["ImageID", "Source", "LabelName", "Confidence"]:
            raise ValueError("unexpected human-verified TRAIN label schema")
        for row in reader:
            image_id = row["ImageID"]
            if image_id not in candidate_ids or row["Source"] != "verification":
                continue
            label = row["LabelName"]
            pair = (image_id, label)
            if pair in seen:
                raise ValueError("duplicate human-verified image/class row")
            seen.add(pair)
            confidence = int(row["Confidence"])
            if confidence not in (0, 1):
                raise ValueError("human verification confidence must be binary")
            group = group_by_image[image_id]
            split = (
                "validation"
                if int(hashlib.sha256(f"17:{group}".encode()).hexdigest()[:8], 16) % 5 == 0
                else "train"
            )
            support[label][split][confidence] += 1
            labeled_images.add(image_id)

    floor_counts = {
        str(minimum): sum(
            all(
                support[label][split][0] >= minimum and support[label][split][1] >= minimum
                for split in ("train", "validation")
            )
            for label in support
        )
        for minimum in (5, 10, 25, 50)
    }
    both_splits = sum(
        all(
            support[label][split][0] > 0 and support[label][split][1] > 0
            for split in ("train", "validation")
        )
        for label in support
    )
    per_class = [
        {
            "label_name": label,
            "train_positive": counts["train"][1],
            "train_negative": counts["train"][0],
            "validation_positive": counts["validation"][1],
            "validation_negative": counts["validation"][0],
        }
        for label, counts in support.items()
    ]
    per_class.sort(
        key=lambda item: (
            -min(
                item[key]
                for key in (
                    "train_positive",
                    "train_negative",
                    "validation_positive",
                    "validation_negative",
                )
            ),
            item["label_name"],
        )
    )
    combined = {
        "schema_version": 1,
        "id": "open-images-train-rights-pilot-1000-20261209",
        "status": "RIGHTS_REVIEW_OPEN_NOT_ADMITTED_FOR_FITTING",
        "selection": {
            "seed": 17,
            "sample_size": 1000,
            "unique_image_ids": len(ids),
            "unique_uploader_groups": len(groups),
            "full_sample_sha256": SAMPLE_SHA256,
            "prior_100_summary_sha256": PRIOR_RIGHTS_SHA256,
            "incremental_900_sample_sha256": INCREMENTAL_SAMPLE_SHA256,
            "incremental_900_results_sha256": INCREMENTAL_RESULTS_SHA256,
        },
        "page_results": dict(sorted(page_counts.items())),
        "page_shows_cc_by_2_fraction": page_counts["page_shows_cc_by_2"] / 1000,
        "media_downloaded": False,
        "gpu_used": False,
        "model_loaded": False,
        "fit_admitted": False,
    }
    label_result = {
        "schema_version": 1,
        "id": "open-images-rights-cohort-label-support-1000-20261209",
        "status": "TASK_SUPPORT_SCREEN_ONLY_RIGHTS_NOT_CLEARED",
        "selection_sample_sha256": SAMPLE_SHA256,
        "human_verified_train_labels_sha256": LABELS_SHA256,
        "split_rule": (
            "Validation iff int(SHA256('17:' + AuthorProfileURL)[:8], 16) mod 5 == 0; "
            "split is group-disjoint and fixed without using labels."
        ),
        "scope": {
            "sample_images": 1000,
            "unique_uploader_groups": len(groups),
            "page_display_cc_by_2": page_counts["page_shows_cc_by_2"],
            "candidate_images_with_verified_labels": len(labeled_images),
            "verified_image_class_rows": len(seen),
            "pixels_or_media_accessed": False,
            "validation_or_test_labels_accessed": False,
            "fitting_or_model_evaluation": False,
        },
        "class_support": {
            "classes_with_positive_and_negative_in_both_splits": both_splits,
            "classes_meeting_positive_and_negative_floor_per_split": {
                key: floor_counts[key] for key in ("5", "10", "25", "50")
            },
            "classes": per_class,
        },
        "fit_admitted": False,
        "limitations": [
            "Flickr page license displays do not establish uploader authority, privacy/publicity "
            "clearance, or permission to use the dataset for model fitting.",
            "Missing verification rows are unknown and were not treated as negatives.",
            "This small deterministic uploader-group support screen is not model validation or a "
            "population estimate.",
        ],
    }
    return combined, label_result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-rights-summary", type=Path, required=True)
    parser.add_argument("--full-sample", type=Path, required=True)
    parser.add_argument("--incremental-sample", type=Path, required=True)
    parser.add_argument("--incremental-results", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--rights-output", type=Path, required=True)
    parser.add_argument("--support-output", type=Path, required=True)
    args = parser.parse_args()
    for path, expected in (
        (args.prior_rights_summary, PRIOR_RIGHTS_SHA256),
        (args.full_sample, SAMPLE_SHA256),
        (args.incremental_sample, INCREMENTAL_SAMPLE_SHA256),
        (args.incremental_results, INCREMENTAL_RESULTS_SHA256),
        (args.labels, LABELS_SHA256),
    ):
        if _sha256(path) != expected:
            raise ValueError(f"pinned input hash mismatch: {path.name}")
    results = [
        json.loads(line)
        for line in args.incremental_results.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rights, support = audit(
        _load(args.prior_rights_summary),
        _load(args.full_sample),
        _load(args.incremental_sample),
        results,
        args.labels,
    )
    for path, value in ((args.rights_output, rights), (args.support_output, support)):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
    print(
        json.dumps(
            {"rights": rights, "label_support": support},
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
