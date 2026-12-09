"""Measure source-group connectivity induced by target and choice-donor records."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

CONDITIONS = ("hard_distractors", "random_distractors")


def identity(sample_id: str) -> tuple[str, str]:
    parts = sample_id.removesuffix(".flac").split("-")
    if len(parts) != 3 or not all(parts):
        raise ValueError(f"invalid LibriSpeech sample ID: {sample_id}")
    return parts[0], parts[1]


def source_groups(row: dict[str, Any], conditions: tuple[str, ...], level: str) -> set[str]:
    if level not in {"speaker", "chapter"}:
        raise ValueError(f"unsupported source group level: {level}")
    sample_ids = [str(row["id"])]
    for condition in conditions:
        sample_ids.extend(
            str(donor["sample_id"])
            for donor in row["distractors_by_condition"][condition]
        )
    parsed = [identity(sample_id) for sample_id in sample_ids]
    if level == "speaker":
        return {speaker for speaker, _ in parsed}
    return {f"{speaker}-{chapter}" for speaker, chapter in parsed}


def connectivity(
    rows: list[dict[str, Any]], conditions: tuple[str, ...], level: str
) -> dict[str, Any]:
    if not rows:
        raise ValueError("cohort must not be empty")
    parent = list(range(len(rows)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    question_indexes_by_group: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        for group in source_groups(row, conditions, level):
            question_indexes_by_group[group].append(index)

    for indexes in question_indexes_by_group.values():
        for index in indexes[1:]:
            union(indexes[0], index)

    component_sizes = Counter(find(index) for index in range(len(rows)))
    return {
        "question_count": len(rows),
        "connected_component_count": len(component_sizes),
        "largest_component_questions": max(component_sizes.values()),
        "unique_source_group_count": len(question_indexes_by_group),
        "max_questions_per_source_group": max(
            len(indexes) for indexes in question_indexes_by_group.values()
        ),
    }


def audit_file(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    conditions: dict[str, Any] = {}
    for name, selected in (
        ("hard_only", (CONDITIONS[0],)),
        ("random_only", (CONDITIONS[1],)),
        ("both_choice_banks", CONDITIONS),
    ):
        conditions[name] = {
            level: connectivity(rows, selected, level)
            for level in ("speaker", "chapter")
        }
    return {
        "schema_version": 1,
        "audit_id": "librispeech-other500-choice-group-connectivity-20261209",
        "scope": "post-hoc metadata-only source-connectivity audit; no model inference",
        "input": {
            "path_name": path.name,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "question_count": len(rows),
        },
        "connectivity": conditions,
        "interpretation": {
            "question_groups_are_independent": False,
            "bootstrap_scope": "conditional on the fixed materialized choice banks",
            "book_identity": "not separately joined in this audit",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"audit output already exists: {args.output}")
    result = audit_file(args.examples)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
