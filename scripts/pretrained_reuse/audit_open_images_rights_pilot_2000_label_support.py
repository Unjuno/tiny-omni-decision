"""Count verified TRAIN label support in the fixed Open Images rights pilot."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PINNED = {
    "sample": "a592fdeda44d59be947fa2df4f9c791c6920f4e99913a47f95b7bd4de1099ff1",
    "first_sample": "aca63feb72037d361b9a33605bac0c2a0f779fc3725168351cdffb8c108344bd",
    "first_results": "0e6f317c32c085bdbfcbf0d38ff857149517065eb041b4a4ba8ee997471350b2",
    "second_sample": "57ccdfd7b1f27de722dd1a7c5dec1aa465a929823a47b9257eb9354cef70582b",
    "second_results": "683a76035d6bf0f7c0f6eb206338cc192015c62cb7761af5f00dfe97f4e00835",
    "rights_aggregate": "483b3e771a76345bd99144116fdec4995c8c6fa87f58649a8b119166aa54ba0f",
    "labels": "f9bec2d40b4e12d67c9f726292b5db88285713267fc3dc6496ae72839b2fd9de",
}
_HEADER = ["ImageID", "Source", "LabelName", "Confidence"]


def _read_json(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def _ids(rows: list[dict[str, Any]], field: str) -> list[str]:
    values = [row.get(field) for row in rows]
    if any(not isinstance(value, str) or not value for value in values):
        raise ValueError(f"rows require nonempty {field}")
    if len(values) != len(set(values)):
        raise ValueError(f"duplicate {field}")
    return values


def _split(group_id: str) -> str:
    value = int(hashlib.sha256(f"17:{group_id}".encode()).hexdigest()[:8], 16)
    return "validation" if value % 5 == 0 else "train"


def audit_label_support(
    full_sample: dict[str, Any],
    first_sample: dict[str, Any],
    first_results: dict[str, Any],
    second_sample: dict[str, Any],
    second_results: dict[str, Any],
    rights_aggregate: dict[str, Any],
    labels_path: Path,
) -> dict[str, Any]:
    samples = (full_sample, first_sample, second_sample)
    if any(sample.get("media_downloaded") is not False for sample in samples):
        raise ValueError("samples must explicitly attest that media was not downloaded")
    if full_sample.get("seed") != 17 or full_sample.get("sample_size") != 2000:
        raise ValueError("expected fixed seed-17 2000-row TRAIN sample")
    if first_sample.get("seed") != 17 or first_sample.get("sample_size") != 1000:
        raise ValueError("expected the first frozen seed-17 1000-row sample")
    if second_sample.get("seed") != 17 or second_sample.get("sample_size") != 1000:
        raise ValueError("expected the second frozen seed-17 1000-row sample")
    full_rows = full_sample.get("records")
    first_rows = first_sample.get("records")
    second_rows = second_sample.get("records")
    if not all(isinstance(rows, list) for rows in (full_rows, first_rows, second_rows)):
        raise ValueError("sample records must be lists")
    if len(full_rows) != 2000 or len(first_rows) != 1000 or len(second_rows) != 1000:
        raise ValueError("expected 2000 rows as two ordered 1000-row cohorts")
    image_ids = _ids(full_rows, "ImageID")
    author_profiles = _ids(full_rows, "AuthorProfileURL")
    if full_rows[:1000] != first_rows or full_rows[1000:] != second_rows:
        raise ValueError("sample halves do not reproduce the full ordered sample")

    if rights_aggregate.get("fit_admitted") is not False or rights_aggregate.get(
        "media_downloaded"
    ) is not False:
        raise ValueError("rights aggregate must remain metadata-only and not admitted")
    if rights_aggregate.get("selection", {}).get("full_sample_sha256") != PINNED["sample"]:
        raise ValueError("rights aggregate is for a different frozen cohort")
    if rights_aggregate.get("page_results", {}).get("page_shows_cc_by_2") != 1624:
        raise ValueError("unexpected rights-visible candidate count")

    first = first_results.get("results", [])
    second = second_results.get("results", [])
    if first_results.get("media_downloaded") is not False:
        raise ValueError("first page results must explicitly attest no media download")
    if second_results.get("media_downloaded") is not False:
        raise ValueError("second page results must explicitly attest no media download")
    if second_results.get("sample_input", {}).get("sha256") != PINNED["second_sample"]:
        raise ValueError("second page results reference a different sample")
    first_ids = {row.get("ImageID") for row in first}
    second_ids = {row.get("ImageID") for row in second}
    if len(first) != 1000 or first_ids != set(image_ids[:1000]):
        raise ValueError("first page results do not exactly cover the first cohort")
    if len(second) != 1000 or second_ids != set(image_ids[1000:]):
        raise ValueError("second page results do not exactly cover the second cohort")
    by_id = {row["ImageID"]: row for row in [*first, *second]}
    if len(by_id) != 2000:
        raise ValueError("page result IDs must be unique across both cohorts")
    page_counts = Counter(row.get("result", "unknown") for row in by_id.values())
    if dict(sorted(page_counts.items())) != rights_aggregate.get("page_results"):
        raise ValueError("page-result rows do not reproduce the pinned aggregate counts")
    page_eligible = {
        image_id for image_id, row in by_id.items() if row.get("result") == "page_shows_cc_by_2"
    }
    if len(page_eligible) != 1624:
        raise ValueError("page-visible CC BY 2.0 filter does not yield 1,624 rows")

    group_by_image = {row["ImageID"]: row["AuthorProfileURL"] for row in full_rows}
    support: dict[str, dict[str, Counter[int]]] = defaultdict(
        lambda: {"train": Counter(), "validation": Counter()}
    )
    seen: set[tuple[str, str]] = set()
    labeled_images: set[str] = set()
    with labels_path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != _HEADER:
            raise ValueError("unexpected human-verified TRAIN label schema")
        for row in reader:
            image_id = row["ImageID"]
            if image_id not in page_eligible or row["Source"] != "verification":
                continue
            label = row["LabelName"]
            pair = (image_id, label)
            if not label or pair in seen:
                raise ValueError("empty label or duplicate verified image/class row")
            seen.add(pair)
            confidence = int(row["Confidence"])
            if confidence not in (0, 1):
                raise ValueError("verification confidence must be binary")
            group = group_by_image[image_id]
            support[label][_split(group)][confidence] += 1
            labeled_images.add(image_id)

    floors = (5, 10, 25, 50)
    floor_counts = {
        str(floor): sum(
            all(
                support[label][split][0] >= floor and support[label][split][1] >= floor
                for split in ("train", "validation")
            )
            for label in support
        )
        for floor in floors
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
            "train_explicit_negative": counts["train"][0],
            "validation_positive": counts["validation"][1],
            "validation_explicit_negative": counts["validation"][0],
        }
        for label, counts in support.items()
    ]
    per_class.sort(
        key=lambda row: (
            -min(
                row[key]
                for key in (
                    "train_positive",
                    "train_explicit_negative",
                    "validation_positive",
                    "validation_explicit_negative",
                )
            ),
            row["label_name"],
        )
    )
    split_sizes = Counter(_split(group_by_image[image_id]) for image_id in page_eligible)
    return {
        "schema_version": 1,
        "id": "open-images-rights-pilot-2000-verified-label-support-20261210",
        "status": "TRAIN_LABEL_SUPPORT_SCREEN_ONLY_RIGHTS_NOT_CLEARED",
        "cohort": {
            "sample_size": 2000,
            "unique_image_ids": len(image_ids),
            "unique_author_profiles": len(author_profiles),
            "current_page_cc_by_2_candidates": len(page_eligible),
            "verified_label_images": len(labeled_images),
            "verified_image_class_rows": len(seen),
            "group_split_image_counts": dict(sorted(split_sizes.items())),
        },
        "class_support": {
            "classes_with_positive_and_explicit_negative_in_both_splits": both_splits,
            "classes_meeting_positive_and_negative_floor_per_split": floor_counts,
            "classes": per_class,
        },
        "inputs": {
            "sample_sha256": PINNED["sample"],
            "first_page_results_sha256": PINNED["first_results"],
            "second_page_results_sha256": PINNED["second_results"],
            "rights_aggregate_sha256": PINNED["rights_aggregate"],
            "train_verified_labels_sha256": PINNED["labels"],
        },
        "scope": {
            "train_labels_only": True,
            "validation_or_test_annotations_accessed": False,
            "pixels_or_media_accessed": False,
            "model_loaded": False,
            "fit_or_model_evaluation": False,
            "sealed_audit_accessed": False,
            "gpu_used": False,
        },
        "limitations": [
            "fixed hash-ranked TRAIN sample, not a population-rate estimate",
            (
                "current page CC BY 2.0 display is not legal clearance or proof of "
                "collection-time rights"
            ),
            "missing verified labels are unknown and were not treated as negatives",
            (
                "the within-TRAIN author-profile split is a support diagnostic, not a model "
                "validation set"
            ),
            "no task is admitted and no performance claim is made",
        ],
    }


def audit_files(
    sample_path: Path,
    first_sample_path: Path,
    first_results_path: Path,
    second_sample_path: Path,
    second_results_path: Path,
    rights_aggregate_path: Path,
    labels_path: Path,
) -> dict[str, Any]:
    files = {
        "sample": sample_path,
        "first_sample": first_sample_path,
        "first_results": first_results_path,
        "second_sample": second_sample_path,
        "second_results": second_results_path,
        "rights_aggregate": rights_aggregate_path,
        "labels": labels_path,
    }
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()}
    if hashes["sample"] != PINNED["sample"]:
        raise ValueError("full sample hash mismatch")
    if hashes["first_sample"] != PINNED["first_sample"]:
        raise ValueError("first sample hash mismatch")
    if hashes["second_sample"] != PINNED["second_sample"]:
        raise ValueError("second sample hash mismatch")
    if hashes["first_results"] != PINNED["first_results"]:
        raise ValueError("first results hash mismatch")
    if hashes["second_results"] != PINNED["second_results"]:
        raise ValueError("second results hash mismatch")
    if hashes["rights_aggregate"] != PINNED["rights_aggregate"]:
        raise ValueError("rights aggregate hash mismatch")
    if hashes["labels"] != PINNED["labels"]:
        raise ValueError("verified-label CSV hash mismatch")

    full_sample, _ = _read_json(sample_path)
    first_sample, _ = _read_json(first_sample_path)
    first_results, _ = _read_json(first_results_path)
    second_sample, _ = _read_json(second_sample_path)
    second_results, _ = _read_json(second_results_path)
    rights_aggregate, _ = _read_json(rights_aggregate_path)
    return audit_label_support(
        full_sample,
        first_sample,
        first_results,
        second_sample,
        second_results,
        rights_aggregate,
        labels_path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--first-sample", type=Path, required=True)
    parser.add_argument("--first-results", type=Path, required=True)
    parser.add_argument("--second-sample", type=Path, required=True)
    parser.add_argument("--second-results", type=Path, required=True)
    parser.add_argument("--rights-aggregate", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("output path must be new; prior artifacts are preserved")
    result = audit_files(
        args.sample,
        args.first_sample,
        args.first_results,
        args.second_sample,
        args.second_results,
        args.rights_aggregate,
        args.labels,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result["cohort"], indent=2, sort_keys=True))
    print(
        json.dumps(
            result["class_support"]["classes_meeting_positive_and_negative_floor_per_split"],
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
