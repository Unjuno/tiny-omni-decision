"""Audit whether LibriSpeech transcript-choice labels leak option-length cues."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _validate_rows(rows: list[dict[str, Any]], condition: str) -> None:
    if not rows:
        raise ValueError(f"{condition} input must not be empty")
    ids = [row.get("id") for row in rows]
    if any(not isinstance(value, str) or not value for value in ids):
        raise ValueError(f"{condition} rows need nonempty string IDs")
    if len(ids) != len(set(ids)):
        raise ValueError(f"{condition} rows contain duplicate IDs")
    for row in rows:
        options = row.get("options")
        target = row.get("target")
        if not isinstance(options, list) or len(options) != 4:
            raise ValueError(f"{condition} row {row['id']} must have four options")
        if any(not isinstance(option, str) or not option.strip() for option in options):
            raise ValueError(f"{condition} row {row['id']} has an invalid option")
        normalized = [" ".join(option.upper().split()) for option in options]
        if len(normalized) != len(set(normalized)):
            raise ValueError(f"{condition} row {row['id']} has duplicate options")
        normalized_target = " ".join(str(target).upper().split())
        if normalized.count(normalized_target) != 1:
            raise ValueError(f"{condition} row {row['id']} target is not unique")


def _expected_accuracy(values: list[int], target_index: int, rule: str) -> float:
    if rule == "shortest":
        selected = [index for index, value in enumerate(values) if value == min(values)]
    elif rule == "longest":
        selected = [index for index, value in enumerate(values) if value == max(values)]
    else:
        median = statistics.median(values)
        distances = [abs(value - median) for value in values]
        best_distance = min(distances)
        selected = [index for index, value in enumerate(distances) if value == best_distance]
    return 1.0 / len(selected) if target_index in selected else 0.0


def _midrank(values: list[int], target_index: int) -> float:
    target_value = values[target_index]
    below = sum(value < target_value for value in values)
    tied = sum(value == target_value for value in values)
    return 1.0 + below + (tied - 1) / 2.0


def _condition_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    rules = ("shortest", "longest", "closest_median")
    scores = {unit: {rule: [] for rule in rules} for unit in ("words", "characters")}
    target_ranks = {unit: [] for unit in scores}
    target_positions = [0, 0, 0, 0]

    for row in rows:
        normalized_options = [" ".join(option.upper().split()) for option in row["options"]]
        normalized_target = " ".join(row["target"].upper().split())
        target_index = normalized_options.index(normalized_target)
        target_positions[target_index] += 1
        counts = {
            "words": [len(option.split()) for option in normalized_options],
            "characters": [len(option.replace(" ", "")) for option in normalized_options],
        }
        for unit, values in counts.items():
            target_ranks[unit].append(_midrank(values, target_index))
            for rule in rules:
                scores[unit][rule].append(_expected_accuracy(values, target_index, rule))

    count = len(rows)
    return {
        "count": count,
        "uniform_chance_accuracy": 0.25,
        "target_option_position_counts": target_positions,
        "heuristics": {
            unit: {
                "expected_accuracy": {
                    rule: sum(values) / count for rule, values in rules_by_unit.items()
                },
                "target_length_midranks_1_to_4": {
                    "mean": sum(target_ranks[unit]) / count,
                    "median": statistics.median(target_ranks[unit]),
                },
            }
            for unit, rules_by_unit in scores.items()
        },
    }


def audit(random_path: Path, hard_path: Path) -> dict[str, Any]:
    random_rows = _read_rows(random_path)
    hard_rows = _read_rows(hard_path)
    _validate_rows(random_rows, "random distractor")
    _validate_rows(hard_rows, "hard distractor")

    def paired_signature(rows: list[dict[str, Any]]) -> dict[str, tuple[str, tuple[str, ...]]]:
        return {
            row["id"]: (
                " ".join(row["target"].upper().split()),
                tuple(" ".join(option.upper().split()) for option in row["options"]),
            )
            for row in rows
        }

    random_signature = paired_signature(random_rows)
    hard_signature = paired_signature(hard_rows)
    if random_signature.keys() != hard_signature.keys():
        raise ValueError("paired conditions do not have identical sample IDs")
    if any(random_signature[key][0] != hard_signature[key][0] for key in random_signature):
        raise ValueError("paired conditions have different targets")

    def target_position(row: dict[str, Any]) -> int:
        normalized_options = [" ".join(option.upper().split()) for option in row["options"]]
        normalized_target = " ".join(row["target"].upper().split())
        return normalized_options.index(normalized_target)

    random_positions = {row["id"]: target_position(row) for row in random_rows}
    hard_positions = {row["id"]: target_position(row) for row in hard_rows}

    return {
        "format": "librispeech_option_length_shortcut_audit_v1",
        "scope": "exposed development-task data diagnostic; not a model-quality result",
        "paired_conditions": {
            "same_ids": True,
            "same_targets": True,
            "same_option_order": all(
                random_signature[key][1] == hard_signature[key][1]
                for key in random_signature
            ),
            "same_target_positions": all(
                random_positions[key] == hard_positions[key] for key in random_positions
            ),
            "count": len(random_rows),
        },
        "conditions": {
            "random_distractors": _condition_metrics(random_rows),
            "hard_distractors": _condition_metrics(hard_rows),
        },
        "inputs": {
            "random_distractors": {
                "path": str(random_path),
                "sha256": sha256_file(random_path),
            },
            "hard_distractors": {
                "path": str(hard_path),
                "sha256": sha256_file(hard_path),
            },
        },
        "limitations": [
            "The heuristic rules are diagnostics, not candidate models for selection.",
            "The source is an already exposed development split; no blind-set claim is made.",
            "Text length cues do not establish or refute audio dependence by themselves.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--random-jsonl", type=Path, required=True)
    parser.add_argument("--hard-jsonl", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite audit output: {args.output}")
    result = audit(args.random_jsonl, args.hard_jsonl)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
