"""Create a conservative, train-only JCommonsenseMorality group split.

Rows are grouped by all adjacent high-similarity links, exact candidate-pair
skeletons, duplicate sentences and high-similarity text neighbors before a
seeded split. These are content-derived groups, not recovered annotator pair
IDs or source identities. Only the supplied official train CSV is read.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from scripts.audit_jcommonsense_morality_data import (
    Example,
    load_split,
    pair_skeleton,
    sha256,
)
from scripts.make_jcommonsense_train_group_split import index_hash

SOURCE_TRAIN_SHA256 = "46c01bdb6e2f79c2bb2c553606813bc887bda3670949a188b764ccc70b96c828"


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, item: int) -> int:
        parent = self.parent[item]
        if parent != item:
            self.parent[item] = self.find(parent)
        return self.parent[item]

    def union(self, left: int, right: int) -> None:
        a, b = self.find(left), self.find(right)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def char_bigrams(text: str) -> set[str]:
    return {text[index : index + 2] for index in range(max(0, len(text) - 1))}


def normalized_label_counts(examples: list[Example], indices: list[int]) -> dict[str, int]:
    counts = Counter(examples[index]["label"] for index in indices)
    return {str(label): counts[label] for label in (0, 1)}


def make_grouped_split_v2(
    examples: list[Example],
    *,
    seed: int = 17,
    validation_fraction: float = 0.2,
) -> dict[str, Any]:
    if not 0.05 <= validation_fraction <= 0.5:
        raise ValueError("validation_fraction must be between 0.05 and 0.5")
    if len(examples) < 4:
        raise ValueError("at least four rows are required")

    texts = [row["text"] for row in examples]
    uf = UnionFind(len(examples))
    adjacent_edge_count = 0
    exact_template_edges = 0
    first_by_template: dict[str, int] = {}
    adjacent_similarity_threshold = 0.5
    template_literal_minimum = 8
    template_maximum_holes = 3

    for index in range(len(texts) - 1):
        similarity = SequenceMatcher(
            None, texts[index], texts[index + 1], autojunk=False
        ).ratio()
        if similarity < adjacent_similarity_threshold:
            continue
        uf.union(index, index + 1)
        adjacent_edge_count += 1
        skeleton = pair_skeleton(texts[index], texts[index + 1])
        if (
            len(skeleton.replace("¤", "")) >= template_literal_minimum
            and skeleton.count("¤") <= template_maximum_holes
        ):
            first = first_by_template.setdefault(skeleton, index)
            before = uf.find(index) != uf.find(first)
            uf.union(index, first)
            uf.union(index + 1, first)
            exact_template_edges += before

    first_by_text: dict[str, int] = {}
    for index, text in enumerate(texts):
        first = first_by_text.setdefault(text, index)
        uf.union(index, first)

    # Find non-adjacent near duplicates. Character bigram postings keep the
    # comparison bounded; a strict edit similarity then decides group edges.
    grams = [char_bigrams(text) for text in texts]
    postings: dict[str, list[int]] = defaultdict(list)
    for index, item_grams in enumerate(grams):
        for gram in item_grams:
            postings[gram].append(index)
    # Keep all postings. The independent cross-fold audit uses the same broad
    # character-bigram candidate discovery and must not miss common-phrase hits.
    max_posting_size = len(examples)
    postings = {
        gram: indices
        for gram, indices in postings.items()
        if len(indices) <= max_posting_size
    }
    near_duplicate_pairs = 0
    similarity_comparisons = 0
    length_difference_fraction = 0.15
    jaccard_minimum = 0.18
    near_similarity_minimum = 0.88
    for left, text in enumerate(texts):
        candidates: set[int] = set()
        for gram in grams[left]:
            candidates.update(postings.get(gram, ()))
        for right in candidates:
            if right <= left:
                continue
            other = texts[right]
            if abs(len(text) - len(other)) > max(
                3, int(max(len(text), len(other)) * length_difference_fraction)
            ):
                continue
            union = grams[left] | grams[right]
            jaccard = len(grams[left] & grams[right]) / len(union) if union else 0.0
            if jaccard < jaccard_minimum:
                continue
            similarity_comparisons += 1
            similarity = SequenceMatcher(None, text, other, autojunk=False).ratio()
            if similarity >= near_similarity_minimum:
                uf.union(left, right)
                near_duplicate_pairs += 1

    group_by_root: dict[int, list[int]] = defaultdict(list)
    for index in range(len(examples)):
        group_by_root[uf.find(index)].append(index)
    group_ids = [uf.find(index) for index in range(len(examples))]
    ordered_groups = sorted(group_by_root)
    random.Random(seed).shuffle(ordered_groups)
    validation_target = round(len(examples) * validation_fraction)
    validation_groups: set[int] = set()
    validation_count = 0
    for group_id in ordered_groups:
        if validation_count >= validation_target:
            break
        validation_groups.add(group_id)
        validation_count += len(group_by_root[group_id])

    validation_indices = sorted(
        row
        for group_id in validation_groups
        for row in group_by_root[group_id]
    )
    validation_set = set(validation_indices)
    train_indices = [index for index in range(len(examples)) if index not in validation_set]
    text_overlap = len({texts[i] for i in train_indices} & {texts[i] for i in validation_indices})
    crossing_adjacent_edges = sum(
        (index in validation_set) != (index + 1 in validation_set)
        for index in range(len(texts) - 1)
        if SequenceMatcher(None, texts[index], texts[index + 1], autojunk=False).ratio()
        >= adjacent_similarity_threshold
    )
    if text_overlap or crossing_adjacent_edges:
        raise AssertionError("group split integrity check failed")

    return {
        "source_train_sha256": "",
        "seed": seed,
        "requested_validation_fraction": validation_fraction,
        "train_indices": train_indices,
        "validation_indices": validation_indices,
        "train_index_sha256": index_hash(train_indices),
        "validation_index_sha256": index_hash(validation_indices),
        "group_id_by_source_row": group_ids,
        "summary": {
            "total_rows": len(examples),
            "group_count": len(group_by_root),
            "train_rows": len(train_indices),
            "validation_rows": len(validation_indices),
            "validation_fraction_realized": len(validation_indices) / len(examples),
            "train_label_counts": normalized_label_counts(examples, train_indices),
            "validation_label_counts": normalized_label_counts(
                examples, validation_indices
            ),
            "adjacent_high_similarity_edges_grouped": adjacent_edge_count,
            "adjacent_similarity_threshold": adjacent_similarity_threshold,
            "strict_pair_template_skeletons": len(first_by_template),
            "additional_template_union_edges": exact_template_edges,
            "near_duplicate_edges_grouped": near_duplicate_pairs,
            "near_duplicate_candidate_comparisons": similarity_comparisons,
            "near_duplicate_jaccard_minimum": jaccard_minimum,
            "near_duplicate_similarity_minimum": near_similarity_minimum,
            "near_duplicate_max_length_difference_fraction": length_difference_fraction,
            "max_posting_size": max_posting_size,
            "max_group_rows": max(map(len, group_by_root.values())),
            "exact_text_cross_split_overlap": text_overlap,
            "crossing_adjacent_high_similarity_edges": crossing_adjacent_edges,
            "pair_identity_verified_from_source": False,
            "official_dev_used": False,
            "official_test_used": False,
            "assignment": "seeded group permutation; no label stratification or tuning",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    args = parser.parse_args()
    source_hash = sha256(args.train)
    if source_hash != SOURCE_TRAIN_SHA256:
        raise ValueError("pinned source hash changed; re-audit split rules")
    examples = load_split(args.train)
    result = make_grouped_split_v2(
        examples,
        seed=args.seed,
        validation_fraction=args.validation_fraction,
    )
    result["source_train_sha256"] = source_hash
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
