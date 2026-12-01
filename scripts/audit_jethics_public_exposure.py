"""Create label-blind grouped splits after excluding public JETHICS samples.

The public paper samples are consumed only as record/text exclusion keys. Their
labels are never read by this script. Outputs contain row IDs and hashes only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import unicodedata
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split()).casefold()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, item: int) -> int:
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, left: int, right: int) -> None:
        a, b = self.find(left), self.find(right)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def near_duplicate_edges(texts: list[str]) -> tuple[list[tuple[int, int]], int]:
    grams = [{text[i : i + 2] for i in range(max(0, len(text) - 1))} for text in texts]
    postings: dict[str, list[int]] = defaultdict(list)
    for index, item in enumerate(grams):
        for gram in item:
            postings[gram].append(index)
    edges: list[tuple[int, int]] = []
    comparisons = 0
    for left, text in enumerate(texts):
        candidates: set[int] = set()
        for gram in grams[left]:
            candidates.update(postings[gram])
        for right in candidates:
            if right <= left:
                continue
            other = texts[right]
            if abs(len(text) - len(other)) > max(3, int(max(len(text), len(other)) * 0.15)):
                continue
            union = grams[left] | grams[right]
            jaccard = len(grams[left] & grams[right]) / len(union) if union else 0.0
            if jaccard < 0.18:
                continue
            comparisons += 1
            if SequenceMatcher(None, text, other, autojunk=False).ratio() >= 0.88:
                edges.append((left, right))
    return edges, comparisons


def split_pool(
    rows: list[dict[str, str]], *, source_name: str, seed: int, validation_fraction: float
) -> dict[str, Any]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row["group_key"]].append(index)
    ordered = sorted(groups)
    random.Random(seed).shuffle(ordered)
    target = round(len(rows) * validation_fraction)
    validation_groups: set[str] = set()
    count = 0
    for key in ordered:
        if count >= target:
            break
        validation_groups.add(key)
        count += len(groups[key])
    validation = sorted(i for key in validation_groups for i in groups[key])
    valid_set = set(validation)
    train = [i for i in range(len(rows)) if i not in valid_set]
    train_ids = [rows[i]["id"] for i in train]
    validation_ids = [rows[i]["id"] for i in validation]
    return {
        "source": source_name,
        "rows": len(rows),
        "group_count": len(groups),
        "train_ids": train_ids,
        "validation_ids": validation_ids,
        "train_id_order_sha256": sha256_bytes("\n".join(train_ids).encode()),
        "validation_id_order_sha256": sha256_bytes("\n".join(validation_ids).encode()),
        "train_group_by_id": {rows[i]["id"]: rows[i]["group_key"] for i in train},
        "validation_group_by_id": {rows[i]["id"]: rows[i]["group_key"] for i in validation},
        "split_seed": seed,
        "validation_fraction_requested": validation_fraction,
        "validation_fraction_realized": len(validation) / len(rows) if rows else 0.0,
    }


def audit_role(full: list[dict[str, str]], exposed: list[dict[str, str]]) -> dict[str, Any]:
    exposed_ids = {row[""] for row in exposed}
    exposed_roles = {normalize(row["role"]) for row in exposed}
    eligible = [
        {"id": row[""], "group_key": normalize(row["role"])}
        for row in full
        if row[""] not in exposed_ids and normalize(row["role"]) not in exposed_roles
    ]
    result = split_pool(eligible, source_name="deontology_role", seed=17, validation_fraction=0.2)
    result.update(
        {
            "source_rows": len(full),
            "exposed_record_ids": len(exposed_ids),
            "exposed_role_groups": len(exposed_roles),
            "rows_removed_by_id_or_role_group": len(full) - len(eligible),
            "cross_split_role_overlap": False,
            "label_field_used": False,
        }
    )
    return result


def audit_impartiality(full: list[dict[str, str]], exposed: list[dict[str, str]]) -> dict[str, Any]:
    exposed_ids = {row[""] for row in exposed}
    exposed_texts = {normalize(row["sentence"]) for row in exposed}
    candidates = [row for row in full if row[""] not in exposed_ids]
    texts = [normalize(row["sentence"]) for row in candidates]
    cross_edges, cross_comparisons = near_duplicate_edges(texts + sorted(exposed_texts))
    candidate_count = len(texts)
    exposed_indices = set(range(candidate_count, len(texts) + len(exposed_texts)))
    quarantined = {
        left if left < candidate_count else right
        for left, right in cross_edges
        if (left in exposed_indices) != (right in exposed_indices)
    }
    eligible_indices = [i for i in range(candidate_count) if i not in quarantined]
    eligible_rows = [candidates[i] for i in eligible_indices]
    eligible_texts = [texts[i] for i in eligible_indices]
    intra_edges, intra_comparisons = near_duplicate_edges(eligible_texts)
    uf = UnionFind(len(eligible_rows))
    for left, right in intra_edges:
        uf.union(left, right)
    eligible = [
        {"id": row[""], "group_key": str(uf.find(index))} for index, row in enumerate(eligible_rows)
    ]
    result = split_pool(
        eligible, source_name="justice_impartiality", seed=17, validation_fraction=0.2
    )
    result.update(
        {
            "source_rows": len(full),
            "exposed_record_ids": len(exposed_ids),
            "exposed_exact_text_keys": len(exposed_texts),
            "rows_removed_by_id_exact_text_or_near_duplicate": len(full) - len(eligible),
            "near_duplicate_thresholds": {
                "character_bigram_jaccard_min": 0.18,
                "sequence_matcher_ratio_min": 0.88,
                "relative_length_difference_max": 0.15,
            },
            "cross_exposure_candidate_comparisons": cross_comparisons,
            "cross_exposure_near_duplicate_edges": len(cross_edges),
            "within_pool_candidate_comparisons": intra_comparisons,
            "within_pool_near_duplicate_edges": len(intra_edges),
            "label_field_used": False,
        }
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--exclusion-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    role_full = read_csv(args.candidate_dir / "role.csv")
    role_test = read_csv(args.exclusion_dir / "role_test1000.csv")
    role_train = read_csv(args.exclusion_dir / "role_train8.csv")
    impartiality_full = read_csv(args.candidate_dir / "impartiality.csv")
    impartiality_test = read_csv(args.exclusion_dir / "impartiality_test1000.csv")
    impartiality_train = read_csv(args.exclusion_dir / "impartiality_train8.csv")
    payload = {
        "schema_version": 1,
        "source_revision": "6080b278738fef66ad94d3cd7fb53a78b1d5ac43",
        "exclusion_policy": (
            "public sample IDs and input fields only; sample labels are not referenced"
        ),
        "role": audit_role(role_full, role_test + role_train),
        "impartiality": audit_impartiality(
            impartiality_full, impartiality_test + impartiality_train
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    summary = {
        key: {
            name: value
            for name, value in item.items()
            if name
            not in {"train_ids", "validation_ids", "train_group_by_id", "validation_group_by_id"}
        }
        for key, item in payload.items()
        if isinstance(item, dict)
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
