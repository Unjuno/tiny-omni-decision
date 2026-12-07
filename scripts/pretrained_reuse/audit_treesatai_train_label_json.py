"""Audit TreeSatAI labels for TRAIN filenames only; skip other values."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

from scripts.pretrained_reuse.audit_treesatai_train_file_list import (
    TRAIN_LIST_MD5,
    TRAIN_LIST_SHA256,
    parse_filename,
)

LABELS_MD5 = "656f1b68ec9ab70afd02bb127b75bb24"
LABELS_SHA256 = "dd2619479be89381d1f34a78a6fb63ea7e8a20a8892b31eeba08b1c5c6eaea9b"
LABEL_MEMBER = "labels/TreeSatBA_v9_60m_multi_labels.json"


def _skip_string(text: str, index: int) -> int:
    if text[index] != '"':
        raise ValueError("expected JSON string")
    index += 1
    escaped = False
    while index < len(text):
        char = text[index]
        index += 1
        if escaped:
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == '"':
            return index
    raise ValueError("unterminated JSON string")


def _skip_value(text: str, index: int) -> int:
    """Advance over one JSON value without decoding/materializing its contents."""
    while index < len(text) and text[index].isspace():
        index += 1
    if index == len(text):
        raise ValueError("missing JSON value")
    if text[index] == '"':
        return _skip_string(text, index)
    if text[index] not in "[{":
        while index < len(text) and text[index] not in ",}] \t\r\n":
            index += 1
        return index

    stack = ["]" if text[index] == "[" else "}"]
    index += 1
    while index < len(text) and stack:
        char = text[index]
        if char == '"':
            index = _skip_string(text, index)
            continue
        if char == "[":
            stack.append("]")
        elif char == "{":
            stack.append("}")
        elif char in "]}":
            if char != stack[-1]:
                raise ValueError("mismatched JSON delimiters")
            stack.pop()
        index += 1
    if stack:
        raise ValueError("unterminated JSON container")
    return index


def extract_train_labels(text: str, train_filenames: set[str]) -> tuple[dict[str, Any], int]:
    """Decode values only for exact TRAIN filename keys; skip all other values."""
    decoder = json.JSONDecoder()
    index = 0
    while index < len(text) and text[index].isspace():
        index += 1
    if index == len(text) or text[index] != "{":
        raise ValueError("label JSON must be a top-level object")
    index += 1
    selected: dict[str, Any] = {}
    seen: set[str] = set()
    skipped = 0
    while True:
        while index < len(text) and (text[index].isspace() or text[index] == ","):
            index += 1
        if index == len(text):
            raise ValueError("unterminated top-level label object")
        if text[index] == "}":
            index += 1
            break
        key, index = decoder.raw_decode(text, index)
        if not isinstance(key, str):
            raise ValueError("label object keys must be strings")
        if key in seen:
            raise ValueError(f"duplicate label key: {key}")
        seen.add(key)
        while index < len(text) and text[index].isspace():
            index += 1
        if index == len(text) or text[index] != ":":
            raise ValueError("expected colon after label key")
        index += 1
        while index < len(text) and text[index].isspace():
            index += 1
        if key in train_filenames:
            value, index = decoder.raw_decode(text, index)
            selected[key] = value
        else:
            index = _skip_value(text, index)
            skipped += 1
    if text[index:].strip():
        raise ValueError("unexpected trailing JSON data")
    return selected, skipped


def _read_pinned_bytes(path: Path, *, expected_md5: str, expected_sha256: str) -> bytes:
    data = path.read_bytes()
    md5 = hashlib.md5(data, usedforsecurity=False).hexdigest()
    sha256 = hashlib.sha256(data).hexdigest()
    if md5 != expected_md5 or sha256 != expected_sha256:
        raise ValueError(f"{path.name} does not match pinned TreeSatAI input hashes")
    return data


def audit(train_list_path: Path, labels_zip_path: Path) -> dict[str, Any]:
    train_bytes = _read_pinned_bytes(
        train_list_path, expected_md5=TRAIN_LIST_MD5, expected_sha256=TRAIN_LIST_SHA256
    )
    train_lines = train_bytes.decode("utf-8").splitlines()
    train_rows = [parse_filename(row) for row in train_lines if row.strip()]
    if any(row is None for row in train_rows):
        raise ValueError("TRAIN list contains an unrecognized filename")
    train_names = {row_name for row_name in train_lines if row_name.strip()}
    if len(train_names) != len(train_rows):
        raise ValueError("TRAIN list contains duplicate filenames")

    archive_bytes = _read_pinned_bytes(
        labels_zip_path, expected_md5=LABELS_MD5, expected_sha256=LABELS_SHA256
    )
    with zipfile.ZipFile(labels_zip_path) as archive:
        if archive.namelist() != ["labels/", LABEL_MEMBER]:
            raise ValueError("labels.zip member list differs from the pinned archive")
        with archive.open(LABEL_MEMBER) as stream:
            label_text = stream.read().decode("utf-8")
    del archive_bytes
    labels, skipped_non_train = extract_train_labels(label_text, train_names)
    missing_train = sorted(train_names - labels.keys())
    if missing_train:
        raise ValueError(f"{len(missing_train)} TRAIN filenames have no multi-label entry")

    rows_by_name = {name: parse_filename(name) for name in train_names}
    genus_support: Counter[tuple[str, str]] = Counter()
    label_count_histogram: Counter[str] = Counter()
    proportion_sums: list[float] = []
    partial_proportion_rows = 0
    rows_with_duplicate_genus_components = 0
    components_above_one = 0
    rows_with_sum_above_one = 0
    max_component_value = 0.0
    for name, values in labels.items():
        if not isinstance(values, list) or not values:
            raise ValueError(f"invalid multi-label target for TRAIN filename {name}")
        genus_proportions: dict[str, float] = {}
        total = 0.0
        for item in values:
            if not isinstance(item, list) or len(item) != 2:
                raise ValueError(f"invalid label/proportion pair for TRAIN filename {name}")
            genus, proportion = item
            if not isinstance(genus, str) or not isinstance(proportion, (int, float)):
                raise ValueError(f"invalid genus/proportion types for TRAIN filename {name}")
            proportion = float(proportion)
            if not math.isfinite(proportion) or proportion < 0.0:
                raise ValueError(f"invalid genus value for TRAIN filename {name}")
            genus_proportions[genus] = genus_proportions.get(genus, 0.0) + float(proportion)
            total += float(proportion)
            components_above_one += proportion > 1.0
            max_component_value = max(max_component_value, proportion)
        if total <= 0.0:
            raise ValueError(f"empty total multi-label value for TRAIN filename {name}")
        rows_with_duplicate_genus_components += len(values) > len(genus_proportions)
        for genus in genus_proportions:
            genus_support[(rows_by_name[name]["source"], genus)] += 1
        proportion_sums.append(total)
        partial_proportion_rows += total < 0.995
        rows_with_sum_above_one += total > 1.005
        label_count_histogram[str(len(genus_proportions))] += 1

    return {
        "schema_version": 1,
        "source_revision": "zenodo:6780578@1.0.1",
        "scope": {
            "train_filename_list_hash_verified": True,
            "labels_archive_hash_verified": True,
            "label_values_decoded_only_for_exact_train_filenames": True,
            "non_train_label_values_decoded": False,
            "publisher_test_filename_list_opened": False,
            "publisher_test_metrics_computed": False,
            "geometry_or_media_opened": False,
            "sealed_audit_opened": False,
            "training_or_inference_run": False,
        },
        "train_labels": {
            "train_filenames": len(train_names),
            "matched_train_label_records": len(labels),
            "non_train_values_skipped_without_decoding": skipped_non_train,
            "multi_label_count_histogram": dict(sorted(label_count_histogram.items())),
            "source_by_genus_positive_rows": {
                f"{source}|{genus}": count
                for (source, genus), count in sorted(genus_support.items())
            },
            "proportion_sum_range": [min(proportion_sums), max(proportion_sums)],
            "rows_with_sum_below_0_995_not_renormalized": partial_proportion_rows,
            "rows_with_sum_above_1_005": rows_with_sum_above_one,
            "component_values_above_1": components_above_one,
            "max_component_value": max_component_value,
            "rows_with_duplicate_genus_components_summed_for_support": (
                rows_with_duplicate_genus_components
            ),
            "values_renormalized_or_clipped": False,
            "missing_train_label_records": 0,
        },
        "geometry_parent_or_spatial_group": "UNKNOWN_NOT_AUDITED",
        "admitted_for_model_fit": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-list", type=Path, required=True)
    parser.add_argument("--labels-zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite existing output: {args.output}")
    result = audit(args.train_list, args.labels_zip)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
