"""Audit exact-text label conflicts and inferred-group label composition.

This is a train-only diagnostic. Mixed labels inside content-derived groups are
not treated as annotation errors because source pair/group IDs are unavailable.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scripts.audit_jcommonsense_morality_data import Example, load_split, sha256


def audit_group_label_quality(
    examples: list[Example], group_ids: list[int]
) -> dict[str, Any]:
    if len(examples) != len(group_ids):
        raise ValueError("one group ID is required for every source row")
    by_text: dict[str, list[tuple[int, int]]] = defaultdict(list)
    by_group: dict[int, Counter[int]] = defaultdict(Counter)
    for index, (example, group_id) in enumerate(zip(examples, group_ids, strict=True)):
        by_text[example["text"]].append((index, example["label"]))
        by_group[group_id][example["label"]] += 1

    duplicate_texts = [rows for rows in by_text.values() if len(rows) > 1]
    conflicting_texts = [rows for rows in duplicate_texts if len({label for _, label in rows}) > 1]
    mixed_groups = [counts for counts in by_group.values() if len(counts) > 1]
    rows_in_mixed_groups = sum(sum(counts.values()) for counts in mixed_groups)
    return {
        "rows": len(examples),
        "unique_normalized_texts": len(by_text),
        "duplicate_text_keys": len(duplicate_texts),
        "duplicate_rows": sum(len(rows) for rows in duplicate_texts),
        "exact_text_label_conflict_keys": len(conflicting_texts),
        "conflict_row_indices_and_labels": [
            {"rows": [index for index, _ in rows], "labels": [label for _, label in rows]}
            for rows in conflicting_texts
        ],
        "heuristic_group_count": len(by_group),
        "mixed_label_group_count": len(mixed_groups),
        "mixed_label_group_fraction": len(mixed_groups) / len(by_group) if by_group else 0.0,
        "rows_in_mixed_label_groups": rows_in_mixed_groups,
        "largest_mixed_label_group_rows": max(
            (sum(counts.values()) for counts in mixed_groups), default=0
        ),
        "mixed_group_interpretation": (
            "not an annotation-error estimate; content groups intentionally join "
            "contrasts and near-neighbors, while source pair IDs are unavailable"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--split", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    source_hash = sha256(args.train)
    split = json.loads(args.split.read_text(encoding="utf-8"))
    if split.get("source_train_sha256") != source_hash:
        raise ValueError("split manifest belongs to a different train CSV")
    examples = load_split(args.train)
    group_ids = split.get("group_id_by_source_row")
    if not isinstance(group_ids, list):
        raise ValueError("split manifest is missing group_id_by_source_row")
    result = {
        "source_train_sha256": source_hash,
        "split_manifest_sha256": sha256(args.split),
        "train_index_sha256": split["train_index_sha256"],
        "validation_index_sha256": split["validation_index_sha256"],
        "official_dev_used": False,
        "official_test_used": False,
        "rows_altered_or_removed": False,
        "audit": audit_group_label_quality(examples, group_ids),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result["audit"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
