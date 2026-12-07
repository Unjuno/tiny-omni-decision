"""Find Open Images TRAIN in-house negatives with same-image/class human boxes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

HUMAN_BOX_SOURCES = {"xclick", "activemil"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_hash(path: Path, expected: str | None) -> str:
    actual = _sha256(path)
    if expected and actual.lower() != expected.lower():
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return actual


def audit(
    labels_path: Path,
    boxes_path: Path,
    expected_labels_sha256: str | None = None,
    expected_boxes_sha256: str | None = None,
) -> dict[str, Any]:
    labels_hash = _verify_hash(labels_path, expected_labels_sha256)
    boxes_hash = _verify_hash(boxes_path, expected_boxes_sha256)

    inhouse_pairs: dict[int, set[tuple[str, str]]] = {0: set(), 1: set()}
    negative_pairs_by_class: Counter[str] = Counter()
    positive_pairs_by_class: Counter[str] = Counter()
    label_sources: Counter[str] = Counter()
    with labels_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"ImageID", "Source", "LabelName", "Confidence"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("image-label CSV lacks required columns")
        for row in reader:
            source = row["Source"].strip()
            label_sources[source] += 1
            if source != "verification":
                continue
            confidence = row["Confidence"].strip()
            if confidence not in {"0", "1"}:
                raise ValueError("in-house verification label has non-binary confidence")
            image_id, label = row["ImageID"].strip(), row["LabelName"].strip()
            if not image_id or not label:
                raise ValueError("in-house verification row has an empty key")
            key = (image_id, label)
            class_counts = negative_pairs_by_class if confidence == "0" else positive_pairs_by_class
            if key not in inhouse_pairs[int(confidence)]:
                inhouse_pairs[int(confidence)].add(key)
                class_counts[label] += 1

    box_sources: Counter[str] = Counter()
    box_rows_for_negative: Counter[str] = Counter()
    negative_pairs_by_source: dict[str, set[tuple[str, str]]] = {
        source: set() for source in HUMAN_BOX_SOURCES
    }
    positive_pairs_by_source: dict[str, set[tuple[str, str]]] = {
        source: set() for source in HUMAN_BOX_SOURCES
    }
    conflict_box_rows_by_class: dict[str, Counter[str]] = {
        source: Counter() for source in HUMAN_BOX_SOURCES
    }
    with boxes_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"ImageID", "Source", "LabelName", "Confidence"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("bounding-box CSV lacks required columns")
        for row in reader:
            source = row["Source"].strip()
            box_sources[source] += 1
            if source not in HUMAN_BOX_SOURCES or row["Confidence"].strip() != "1":
                continue
            key = (row["ImageID"].strip(), row["LabelName"].strip())
            if key in inhouse_pairs[0]:
                negative_pairs_by_source[source].add(key)
                conflict_box_rows_by_class[source][key[1]] += 1
                box_rows_for_negative[source] += 1
            if key in inhouse_pairs[1]:
                positive_pairs_by_source[source].add(key)

    negative_matches_by_source = {
        source: len(keys) for source, keys in sorted(negative_pairs_by_source.items())
    }
    positive_matches_by_source = {
        source: len(keys) for source, keys in sorted(positive_pairs_by_source.items())
    }
    negative_matches = set().union(*negative_pairs_by_source.values())
    positive_matches = set().union(*positive_pairs_by_source.values())
    negative_matches_by_class: Counter[str] = Counter(label for _, label in negative_matches)
    positive_matches_by_class: Counter[str] = Counter(label for _, label in positive_matches)
    per_class = {}
    for label in sorted(negative_pairs_by_class.keys() | positive_pairs_by_class.keys()):
        negative_denominator = negative_pairs_by_class[label]
        positive_denominator = positive_pairs_by_class[label]
        per_class[label] = {
            "explicit_inhouse_negative_pairs": negative_denominator,
            "negative_pairs_with_human_box": negative_matches_by_class[label],
            "negative_box_fraction": (
                negative_matches_by_class[label] / negative_denominator
                if negative_denominator
                else None
            ),
            "explicit_inhouse_positive_pairs": positive_denominator,
            "positive_pairs_with_human_box": positive_matches_by_class[label],
            "positive_box_fraction": (
                positive_matches_by_class[label] / positive_denominator
                if positive_denominator
                else None
            ),
        }
    return {
        "inputs": {
            "train_image_labels": {
                "basename": labels_path.name,
                "bytes": labels_path.stat().st_size,
                "sha256": labels_hash,
            },
            "train_boxes": {
                "basename": boxes_path.name,
                "bytes": boxes_path.stat().st_size,
                "sha256": boxes_hash,
            },
        },
        "source_row_counts": {
            "image_labels": dict(sorted(label_sources.items())),
            "boxes": dict(sorted(box_sources.items())),
        },
        "scope": {
            "explicit_inhouse_negative_unique_image_class_pairs": len(inhouse_pairs[0]),
            "negative_pairs_with_boxes_by_source": negative_matches_by_source,
            "negative_pairs_with_any_human_box": len(negative_matches),
            "explicit_inhouse_positive_unique_image_class_pairs": len(inhouse_pairs[1]),
            "positive_pairs_with_boxes_by_source": positive_matches_by_source,
            "positive_pairs_with_any_human_box": len(positive_matches),
            "contradictory_box_rows_by_source": dict(sorted(box_rows_for_negative.items())),
        },
        "per_class": per_class,
        "interpretation_limit": (
            "A same-image/class positive human box is direct annotation disagreement with an "
            "explicit in-house negative, but does not by itself prove which label is correct. "
            "No box is not evidence of absence because box coverage is incomplete. "
            "No image pixels or non-TRAIN labels were inspected."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--boxes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-labels-sha256", required=True)
    parser.add_argument("--expected-boxes-sha256", required=True)
    args = parser.parse_args()
    result = audit(
        args.labels,
        args.boxes,
        args.expected_labels_sha256,
        args.expected_boxes_sha256,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
