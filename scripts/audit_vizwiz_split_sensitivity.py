"""Measure row-target split coverage using publisher train annotations only."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from scripts.audit_vizwiz_train_annotations import (
    DEFAULT_SEED,
    _assign_source_groups,
    load_train_json,
    normalize_text,
)

VALIDATION_ROW_TARGETS = (0.15, 0.20, 0.25, 0.30)


def audit_split_sensitivity(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize coverage and group-size concentration for fixed row targets."""
    scenarios: list[dict[str, Any]] = []
    for validation_fraction in VALIDATION_ROW_TARGETS:
        fractions = {
            "train": 1.0 - validation_fraction,
            "validation": validation_fraction,
        }
        assignments, row_counts, components = _assign_source_groups(
            rows,
            seed=DEFAULT_SEED,
            split_fractions=fractions,
        )
        group_sizes: dict[str, Counter[str]] = {
            "train": Counter(),
            "validation": Counter(),
        }
        answerable_counts: Counter[str] = Counter()
        question_sets: dict[str, set[str]] = {"train": set(), "validation": set()}
        image_sets: dict[str, set[str]] = {"train": set(), "validation": set()}

        for row in rows:
            image_id = row["image"]
            split = assignments[image_id]
            component_id = components[image_id]
            group_sizes[split][component_id] += 1
            answerable_counts[split] += row["answerable"]
            question_sets[split].add(normalize_text(row["question"]))
            image_sets[split].add(image_id)

        split_summaries: dict[str, dict[str, Any]] = {}
        for split in ("train", "validation"):
            sizes = list(group_sizes[split].values())
            row_total = row_counts[split]
            squared_size_total = sum(size * size for size in sizes)
            effective_groups = (
                row_total * row_total / squared_size_total if squared_size_total else 0.0
            )
            split_summaries[split] = {
                "rows": row_total,
                "question_groups": len(sizes),
                "answerable_rows": answerable_counts[split],
                "answerable_rate": answerable_counts[split] / row_total,
                "largest_question_group_rows": max(sizes, default=0),
                "row_weighted_group_concentration_n_eff": effective_groups,
                "image_references": len(image_sets[split]),
            }

        scenarios.append(
            {
                "validation_row_target": validation_fraction,
                "splits": split_summaries,
                "normalized_question_overlap": len(
                    question_sets["train"] & question_sets["validation"]
                ),
                "image_reference_overlap": len(
                    image_sets["train"] & image_sets["validation"]
                ),
            }
        )

    return {
        "schema_version": 1,
        "source": "VizWiz publisher train annotations only",
        "seed": DEFAULT_SEED,
        "grouping": "NFKC casefold whitespace-normalized question; exact image SHA not supplied",
        "media_identity_checked": False,
        "publisher_validation_or_test_annotations_loaded": False,
        "effective_group_count_definition": (
            "(sum of question-group row counts)^2 / sum of squared question-group row counts; "
            "a concentration diagnostic, not a formal independent sample size"
        ),
        "scenarios": scenarios,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit VizWiz train-only split coverage; never open val/test annotations."
    )
    parser.add_argument("--train-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows, source_sha256 = load_train_json(args.train_json)
    receipt = audit_split_sensitivity(rows)
    receipt["source_train_json_sha256"] = source_sha256

    repository_root = Path(__file__).resolve().parents[1]
    output_path = args.output.resolve()
    if output_path == repository_root or repository_root in output_path.parents:
        parser.error("output must be outside the Git repository")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with output_path.open("x", encoding="utf-8") as stream:
            json.dump(receipt, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
    except FileExistsError:
        parser.error("output already exists; choose a new versioned path")


if __name__ == "__main__":
    main()
