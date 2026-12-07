"""Summarize the pinned TreeSatAI TRAIN filename list without opening media."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

SOURCE_REVISION = "zenodo:6780578@1.0.1"
TRAIN_LIST_BYTES = 1_661_374
TRAIN_LIST_MD5 = "a1a0148e8120b0268f76d2e98a68436f"
TRAIN_LIST_SHA256 = "6c4db86a1a30498b3f59681e1fdb2a2a5c0c57e974434ff8a1bc7010ef3d1501"
_NAME = re.compile(r"^(?P<label>.+)_(?P<age>\d+)_(?P<sample_id>\d+)_(?P<source>BI|WEFL)_NLF\.tif$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_filename(name: str) -> dict[str, str] | None:
    match = _NAME.fullmatch(name.strip())
    if match is None:
        return None
    label = match.group("label")
    return {
        "label": label,
        "genus_token": label.split("_", maxsplit=1)[0] if label != "Cleared" else "Cleared",
        "age_class": match.group("age"),
        "sample_id": match.group("sample_id"),
        "source": match.group("source"),
    }


def audit_lines(lines: list[str]) -> dict[str, Any]:
    cleaned = [line.strip() for line in lines if line.strip()]
    duplicates = len(cleaned) - len(set(cleaned))
    if duplicates:
        raise ValueError(f"TRAIN list contains {duplicates} duplicate filenames")

    parsed: list[dict[str, str]] = []
    unparsed = 0
    for name in cleaned:
        row = parse_filename(name)
        if row is None:
            unparsed += 1
        else:
            parsed.append(row)
    if unparsed:
        raise ValueError(f"TRAIN list contains {unparsed} filenames outside the pinned pattern")

    source_counts = Counter(row["source"] for row in parsed)
    label_counts = Counter(row["label"] for row in parsed)
    genus_counts = Counter(row["genus_token"] for row in parsed)
    age_counts = Counter(row["age_class"] for row in parsed)
    source_label_counts = Counter((row["source"], row["label"]) for row in parsed)
    source_genus_counts = Counter((row["source"], row["genus_token"]) for row in parsed)
    source_ids = [(row["source"], row["sample_id"]) for row in parsed]
    source_id_counts = Counter(source_ids)

    # The ID field is named "unique sample ID" by the paper. It is not a
    # spatial/stand parent key; report its uniqueness without calling it an
    # independent-group count.
    return {
        "schema_version": 1,
        "source_revision": SOURCE_REVISION,
        "scope": {
            "official_publisher_partition": "train_filenames.lst only",
            "publisher_test_or_validation_list_opened": False,
            "labels_archive_opened": False,
            "geometry_archive_opened": False,
            "media_opened": False,
            "model_or_features_loaded": False,
            "training_or_inference_run": False,
            "sealed_audit_opened": False,
        },
        "train_list": {
            "records": len(cleaned),
            "unique_filenames": len(set(cleaned)),
            "parsed_records": len(parsed),
            "source_counts": dict(sorted(source_counts.items())),
            "label_token_counts": dict(sorted(label_counts.items())),
            "genus_token_counts": dict(sorted(genus_counts.items())),
            "age_class_counts": dict(sorted(age_counts.items(), key=lambda item: int(item[0]))),
            "source_by_label_counts": {
                f"{source}|{label}": count
                for (source, label), count in sorted(source_label_counts.items())
            },
            "source_by_genus_token_counts": {
                f"{source}|{genus_token}": count
                for (source, genus_token), count in sorted(source_genus_counts.items())
            },
            "unique_source_sample_ids": len(source_id_counts),
            "sample_id_reuse_within_source_groups": sum(
                1 for count in source_id_counts.values() if count > 1
            ),
            "max_rows_per_source_sample_id": max(source_id_counts.values(), default=0),
            "independent_spatial_or_stand_groups": "UNKNOWN_NOT_PRESENT_IN_FILENAME_LIST",
        },
        "interpretation": {
            "BI": (
                "publisher filename source code for federal state forest inventory point data; "
                "higher-confidence source described in paper"
            ),
            "WEFL": (
                "publisher filename source code for forest management stand polygons; paper warns "
                "some labels may be outdated or mislabeled"
            ),
            "sample_id_is_parent_group": False,
            "admitted_for_model_fit": False,
            "disposition": (
                "PROMISING_SENSOR_TASK_REQUIRES_TRAIN_ONLY_SPATIAL_GROUP_AND_LABEL_AUDIT"
            ),
        },
    }


def audit(path: Path, *, require_pinned_hashes: bool = True) -> dict[str, Any]:
    data = path.read_bytes()
    sha256 = hashlib.sha256(data).hexdigest()
    md5 = hashlib.md5(data, usedforsecurity=False).hexdigest()
    if require_pinned_hashes and (
        len(data) != TRAIN_LIST_BYTES or sha256 != TRAIN_LIST_SHA256 or md5 != TRAIN_LIST_MD5
    ):
        raise ValueError("TRAIN filename list does not match the pinned Zenodo v1.0.1 file")
    report = audit_lines(data.decode("utf-8").splitlines())
    report["train_list"].update(
        {
            "bytes": len(data),
            "sha256": sha256,
            "publisher_md5": md5,
            "source_url": "https://zenodo.org/api/records/6780578/files/train_filenames.lst/content",
        }
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-list", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite existing output: {args.output}")
    report = audit(args.train_list)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
