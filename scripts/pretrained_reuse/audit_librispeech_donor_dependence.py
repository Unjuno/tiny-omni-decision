"""Audit dependency induced by reusing LibriSpeech distractor transcripts."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from scripts.pretrained_reuse.audit_librispeech_train_choice_bias import sha256_file

TRAIN_SHA256 = "e1c068a77d89f40b028954a3f5fc0bc340273a2cc1b011bd6b86d556c2a19164"
VALIDATION_SHA256 = "275216551a02203bc9159ebd2cc1046d7a0160203ee66c17f36ed6e6f146838c"


def audit_donor_reuse(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("split must contain rows")
    parents: dict[str, str] = {}
    sizes: Counter[str] = Counter()
    seen: set[str] = set()

    def find(item: str) -> str:
        parents.setdefault(item, item)
        sizes.setdefault(item, 1)
        while parents[item] != item:
            parents[item] = parents[parents[item]]
            item = parents[item]
        return item

    def union(left: str, right: str) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root == right_root:
            return
        if sizes[left_root] < sizes[right_root]:
            left_root, right_root = right_root, left_root
        parents[right_root] = left_root
        sizes[left_root] += sizes[right_root]

    donor_use: Counter[str] = Counter()
    target_ids: set[str] = set()
    for row in rows:
        sample_id = row.get("sample_id")
        donor_ids = row.get("distractor_ids_by_condition", {}).get("exact_wordcount_hard")
        if (
            not isinstance(sample_id, str)
            or not sample_id
            or sample_id in seen
            or not isinstance(donor_ids, list)
            or len(donor_ids) != 3
            or any(not isinstance(donor, str) or not donor for donor in donor_ids)
            or sample_id in donor_ids
            or len(set(donor_ids)) != len(donor_ids)
        ):
            raise ValueError("malformed target or exact-length donor identities")
        seen.add(sample_id)
        target_ids.add(sample_id)
        find(sample_id)
        for donor_id in donor_ids:
            donor_use[donor_id] += 1
            union(sample_id, donor_id)

    foreign_donors = sorted(set(donor_use) - target_ids)
    component_sizes: Counter[str] = Counter()
    for sample_id in target_ids:
        component_sizes[find(sample_id)] += 1
    component_distribution: Counter[int] = Counter(component_sizes.values())
    unique_donors = len(donor_use)
    total_donor_uses = sum(donor_use.values())
    return {
        "rows": len(rows),
        "unique_donor_ids": unique_donors,
        "donor_uses": total_donor_uses,
        "donors_used_multiple_times": sum(count > 1 for count in donor_use.values()),
        "maximum_donor_reuse": max(donor_use.values(), default=0),
        "rows_with_reused_donor": sum(
            any(
                donor_use[donor] > 1
                for donor in row["distractor_ids_by_condition"]["exact_wordcount_hard"]
            )
            for row in rows
        ),
        "donor_ids_missing_as_target_rows": foreign_donors,
        "connected_components": len(component_sizes),
        "component_size_distribution_over_components": {
            str(size): count for size, count in sorted(component_distribution.items())
        },
        "largest_component_rows": max(component_sizes.values(), default=0),
        "component_definition": (
            "undirected graph joining each question target sample ID to its three exact-length "
            "distractor source IDs; components indicate shared donor-source connectivity, not "
            "proof of statistical dependence"
        ),
    }


def _read_checked(path: Path, expected_sha: str, expected_rows: int) -> list[dict[str, Any]]:
    if sha256_file(path) != expected_sha:
        raise ValueError(f"fixed JSONL SHA-256 mismatch: {path}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if len(rows) != expected_rows:
        raise ValueError("fixed JSONL row count mismatch")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    train = _read_checked(args.train, TRAIN_SHA256, 13_902)
    validation = _read_checked(args.validation, VALIDATION_SHA256, 3_467)
    result = {
        "scope": "fixed task JSONL IDs only; no audio, model, or sealed audit",
        "sealed_audit_opened": False,
        "train": audit_donor_reuse(train),
        "validation": audit_donor_reuse(validation),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
