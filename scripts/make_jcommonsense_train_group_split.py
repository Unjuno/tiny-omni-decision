"""Make a deterministic train-only grouped development split.

Only the supplied official train CSV is read. Adjacent rows are inferred pair
candidates, not verified source pair IDs. Exact repeated pair templates and
duplicate normalized sentences are held in one split.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import TypedDict

try:
    from scripts.audit_jcommonsense_morality_data import (
        Example,
        load_split,
        pair_skeleton,
        sha256,
    )
except ModuleNotFoundError as error:
    if error.name != "scripts":
        raise
    from audit_jcommonsense_morality_data import (  # type: ignore[no-redef]
        Example,
        load_split,
        pair_skeleton,
        sha256,
    )


class UnionFind:
    def __init__(self, items: range) -> None:
        self.parent = {item: item for item in items}

    def find(self, item: int) -> int:
        parent = self.parent[item]
        if parent != item:
            self.parent[item] = self.find(parent)
        return self.parent[item]

    def union(self, left: int, right: int) -> None:
        a, b = self.find(left), self.find(right)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


class SplitResult(TypedDict):
    source_train_sha256: str
    seed: int
    requested_validation_fraction: float
    train_indices: list[int]
    validation_indices: list[int]
    train_index_sha256: str
    validation_index_sha256: str
    summary: dict[str, object]


def index_hash(indices: list[int]) -> str:
    return sha256_bytes(("\n".join(map(str, indices)) + "\n").encode("ascii"))


def sha256_bytes(value: bytes) -> str:
    import hashlib

    return hashlib.sha256(value).hexdigest()


def make_grouped_split(
    examples: list[Example], *, seed: int = 17, validation_fraction: float = 0.2
) -> SplitResult:
    if not 0.05 <= validation_fraction <= 0.5:
        raise ValueError("validation_fraction must be between 0.05 and 0.5")
    if len(examples) < 4:
        raise ValueError("at least four rows are required")

    pair_count = len(examples) // 2
    base_group_count = pair_count + (len(examples) % 2)
    groups = UnionFind(range(base_group_count))
    template_first: dict[str, int] = {}
    sentence_first: dict[str, int] = {}

    for pair_id in range(pair_count):
        row_start = pair_id * 2
        left, right = examples[row_start], examples[row_start + 1]
        skeleton = pair_skeleton(left["text"], right["text"])
        literal_length = len(skeleton.replace("¤", ""))
        if literal_length >= 8 and skeleton.count("¤") <= 3:
            prior_pair = template_first.setdefault(skeleton, pair_id)
            groups.union(pair_id, prior_pair)

    for row_index, example in enumerate(examples):
        pair_id = row_index // 2
        prior_pair = sentence_first.setdefault(example["text"], pair_id)
        groups.union(pair_id, prior_pair)

    grouped_rows: dict[int, list[int]] = defaultdict(list)
    for row_index in range(len(examples)):
        grouped_rows[groups.find(row_index // 2)].append(row_index)

    ordered_groups = sorted(grouped_rows)
    random.Random(seed).shuffle(ordered_groups)
    target_validation_rows = round(len(examples) * validation_fraction)
    validation_group_ids: set[int] = set()
    validation_rows = 0
    for group_id in ordered_groups:
        if validation_rows >= target_validation_rows:
            break
        validation_group_ids.add(group_id)
        validation_rows += len(grouped_rows[group_id])

    validation_indices = sorted(
        row
        for group_id in validation_group_ids
        for row in grouped_rows[group_id]
    )
    validation_set = set(validation_indices)
    train_indices = [index for index in range(len(examples)) if index not in validation_set]

    label_counts = {
        "train": dict(sorted(Counter(examples[i]["label"] for i in train_indices).items())),
        "validation": dict(
            sorted(Counter(examples[i]["label"] for i in validation_indices).items())
        ),
    }
    summary = {
        "total_rows": len(examples),
        "train_rows": len(train_indices),
        "validation_rows": len(validation_indices),
        "validation_fraction_realized": len(validation_indices) / len(examples),
        "inferred_adjacent_pair_count": pair_count,
        "unpaired_final_row_count": len(examples) % 2,
        "pair_grouping_verified_from_source": False,
        "row_pair_splits": 0,
        "group_count_after_union": len(grouped_rows),
        "max_group_rows": max(map(len, grouped_rows.values())),
        "exact_text_cross_split_overlap": len(
            {examples[i]["text"] for i in train_indices}
            & {examples[i]["text"] for i in validation_indices}
        ),
        "label_counts_0_and_1": label_counts,
        "official_dev_used": False,
        "official_test_used": False,
        "template_rule": {
            "algorithm": "exact pair_skeleton equality",
            "minimum_literal_characters": 8,
            "maximum_replacement_spans": 3,
            "status": "heuristic candidate grouping",
        },
        "assignment": "seeded group permutation; no label stratification or tuning",
    }
    for pair_start in range(0, len(examples) - 1, 2):
        if (pair_start in validation_set) != (pair_start + 1 in validation_set):
            raise AssertionError("inferred adjacent pair was split across folds")
    if summary["exact_text_cross_split_overlap"] != 0:
        raise AssertionError("exact normalized text overlap across folds")

    return {
        "source_train_sha256": "",
        "seed": seed,
        "requested_validation_fraction": validation_fraction,
        "train_indices": train_indices,
        "validation_indices": validation_indices,
        "train_index_sha256": index_hash(train_indices),
        "validation_index_sha256": index_hash(validation_indices),
        "summary": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    args = parser.parse_args()
    examples = load_split(args.train)
    result = make_grouped_split(
        examples, seed=args.seed, validation_fraction=args.validation_fraction
    )
    result["source_train_sha256"] = sha256(args.train)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
