"""Audit pinned CAP split integrity and TRAIN label support without media access."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

CAP_COMMIT = "8a04fd865667cd80c661e552e260ea0de8ab41d5"
PINNED_HASHES = {
    "README.md": "389ddc8720ecdd8735de2cde4ac655e3f2a895414e7f83ce37c6351d492ad99c",
    "classification/trainvalset_split.json": (
        "247d212ffd40b9e3e78986c24080865206235f56dcec7f20a172314c709f10da"
    ),
    "classification/trainvalset_truth.csv": (
        "4ec19615a87cff5753a40742e6a95ce7ae6c2ab35c63907074ebaddfc06d1cb8"
    ),
    "classification/cap_activity_classification_valset_index.csv": (
        "1d90821954d3d854f39f56016f35e127c5dba063753d6158952ac94c24563738"
    ),
    "classification/cap_labels.csv": (
        "a84a50b57513c195cc4b79b7684d0679b40957e7263d9920bd7a8ef960edfe92"
    ),
}


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_parent(instance_id: str) -> str:
    parent, separator, suffix = instance_id.rpartition("_")
    if not separator or not parent or not suffix.isdigit():
        raise ValueError("CAP instance ID must have a numeric instance suffix")
    return parent


def summarize_cap_train_metadata(
    split: dict[str, list[str]], train_truth_rows: Iterable[tuple[str, str]]
) -> dict:
    """Return aggregate split/label support; omit all source IDs and labels."""
    if set(split) != {"train", "val"}:
        raise ValueError("expected only CAP train and val split lists")
    if any(not isinstance(items, list) or not items for items in split.values()):
        raise ValueError("CAP split lists must be non-empty")
    if any(not isinstance(item, str) or not item for items in split.values() for item in items):
        raise ValueError("CAP split IDs must be non-empty strings")

    train_ids = set(split["train"])
    val_ids = set(split["val"])
    train_parents = {_source_parent(item) for item in train_ids}
    val_parents = {_source_parent(item) for item in val_ids}
    exact_overlap = train_ids & val_ids
    parent_overlap = train_parents & val_parents
    if exact_overlap or parent_overlap:
        raise ValueError("CAP train/val overlap at instance or UUID-prefix level")

    class_rows: Counter[str] = Counter()
    class_ids: dict[str, set[str]] = defaultdict(set)
    class_parents: dict[str, set[str]] = defaultdict(set)
    labels_by_id: dict[str, set[str]] = defaultdict(set)
    train_truth_row_count = 0
    for instance_id, label in train_truth_rows:
        if instance_id not in train_ids:
            raise ValueError("truth iterator returned a non-TRAIN source ID")
        if not label:
            raise ValueError("CAP TRAIN truth label is empty")
        parent = _source_parent(instance_id)
        train_truth_row_count += 1
        class_rows[label] += 1
        class_ids[label].add(instance_id)
        class_parents[label].add(parent)
        labels_by_id[instance_id].add(label)

    if not train_truth_row_count:
        raise ValueError("no CAP TRAIN truth rows were found")
    row_counts = list(class_rows.values())
    parent_counts = [len(value) for value in class_parents.values()]
    labelled_ids = set(labels_by_id)
    train_duplicate_rows = len(split["train"]) - len(train_ids)
    val_duplicate_rows = len(split["val"]) - len(val_ids)
    return {
        "schema_version": 1,
        "status": "SOURCE_SCREEN_ONLY_NOT_ADMITTED_FOR_FIT",
        "scope": {
            "publisher_train_labels_aggregated": True,
            "publisher_val_labels_aggregated": False,
            "validation_media_opened": False,
            "model_or_gpu_used": False,
            "raw_ids_or_per_class_counts_emitted": False,
        },
        "split": {
            "train_list_rows": len(split["train"]),
            "train_unique_instance_ids": len(train_ids),
            "train_repeated_id_rows": train_duplicate_rows,
            "train_uuid_prefix_groups": len(train_parents),
            "val_list_rows": len(split["val"]),
            "val_unique_instance_ids": len(val_ids),
            "val_repeated_id_rows": val_duplicate_rows,
            "val_uuid_prefix_groups": len(val_parents),
            "train_val_exact_id_overlap": len(exact_overlap),
            "train_val_uuid_prefix_overlap": len(parent_overlap),
        },
        "train_label_support": {
            "truth_rows": train_truth_row_count,
            "unique_labelled_instance_ids": len(labelled_ids),
            "split_ids_without_truth": len(train_ids - labelled_ids),
            "ids_with_conflicting_labels": sum(
                len(labels) > 1 for labels in labels_by_id.values()
            ),
            "observed_classes": len(class_rows),
            "rows_per_class_min_median_max": [
                min(row_counts), statistics.median(row_counts), max(row_counts)
            ],
            "uuid_prefix_groups_per_class_min_median_max": [
                min(parent_counts), statistics.median(parent_counts), max(parent_counts)
            ],
            "classes_with_at_least_1000_train_rows": sum(
                count >= 1000 for count in class_rows.values()
            ),
            "classes_with_at_least_200_uuid_prefix_groups": sum(
                count >= 200 for count in parent_counts
            ),
        },
        "interpretation": (
            "The UUID-prefix count is a structural recording-group proxy, not a "
            "verified collector/person/session identity."
        ),
    }


def _iter_train_truth(path: Path, train_ids: set[str]) -> Iterable[tuple[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        header = stream.readline().rstrip("\r\n")
        if header != "# Instance ID,category":
            raise ValueError("unexpected CAP train truth header")
        for line in stream:
            instance_id, separator, remainder = line.rstrip("\r\n").partition(",")
            if instance_id not in train_ids:
                continue
            if not separator:
                raise ValueError("malformed CAP TRAIN truth row")
            yield instance_id, remainder.strip().strip('"')


def audit_source(source_dir: Path) -> dict:
    repository = source_dir / "repository"
    commit = subprocess.check_output(
        ["git", "-C", str(repository), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != CAP_COMMIT:
        raise ValueError("CAP source commit does not match the pinned revision")
    for relative_path, expected_hash in PINNED_HASHES.items():
        if _hash_file(repository / relative_path) != expected_hash:
            raise ValueError(f"CAP source hash mismatch: {relative_path}")
    split = json.loads(
        (repository / "classification" / "trainvalset_split.json").read_text(
            encoding="utf-8"
        )
    )
    train_ids = set(split.get("train", []))
    result = summarize_cap_train_metadata(
        split,
        _iter_train_truth(
            repository / "classification" / "trainvalset_truth.csv", train_ids
        ),
    )
    result["source"] = {
        "repository": "https://github.com/visym/cap",
        "commit": commit,
        "files_sha256": PINNED_HASHES,
        "data_license_claim": "CC BY 4.0",
        "rights_note": (
            "Publisher states participants consented for public sharing to advance "
            "computer-vision research; product-directed commercial scope needs review."
        ),
        "classification_archive_bytes_as_reported": 288_000_000_000,
        "no_media_or_validation_labels_used_for_metrics": True,
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit_source(args.source_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
