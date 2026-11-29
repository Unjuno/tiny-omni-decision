"""Summarize VizWiz train-only crowd-label agreement without exposing content."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scripts.audit_vizwiz_train_annotations import normalize_text

CONFIDENCE_VALUES = {"yes", "maybe", "no"}
ANSWER_TYPES = {"other", "yes/no", "number", "unanswerable"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _median(values: list[int]) -> float | None:
    return float(statistics.median(values)) if values else None


def summarize_train_rows(rows: list[dict[str, Any]], source_sha256: str) -> dict[str, Any]:
    """Create privacy-preserving crowd agreement and question-group aggregates."""
    if not rows:
        raise ValueError("train split is empty")

    labels: Counter[str] = Counter()
    answer_type_labels: dict[str, Counter[str]] = defaultdict(Counter)
    vote_histogram: dict[str, Counter[int]] = {
        "0": Counter(),
        "1": Counter(),
    }
    agreement: dict[str, Counter[str]] = {
        "0": Counter(),
        "1": Counter(),
    }
    crowd_confidence: dict[str, dict[str, Counter[str]]] = {
        "0": {"unanswerable_response": Counter(), "other_response": Counter()},
        "1": {"unanswerable_response": Counter(), "other_response": Counter()},
    }
    answer_diversity: dict[str, list[int]] = {"0": [], "1": []}
    group_labels: dict[str, set[int]] = defaultdict(set)
    group_sizes: Counter[str] = Counter()

    for row_index, row in enumerate(rows):
        label = row.get("answerable")
        answer_type = row.get("answer_type")
        answers = row.get("answers")
        question = row.get("question")
        image = row.get("image")
        if type(label) is not int or label not in (0, 1):
            raise ValueError(f"train row {row_index} has an invalid binary label")
        if answer_type not in ANSWER_TYPES or (answer_type == "unanswerable") != (label == 0):
            raise ValueError(f"train row {row_index} has inconsistent answer type")
        if not isinstance(question, str) or not normalize_text(question):
            raise ValueError(f"train row {row_index} has an empty question")
        if not isinstance(image, str) or not image.strip():
            raise ValueError(f"train row {row_index} has an empty image reference")
        if not isinstance(answers, list) or len(answers) != 10:
            raise ValueError(f"train row {row_index} must have ten crowd answers")

        key = str(label)
        labels[key] += 1
        answer_type_labels[answer_type][key] += 1
        group = normalize_text(question)
        group_labels[group].add(label)
        group_sizes[group] += 1
        normalized_answers: set[str] = set()
        unanswerable_votes = 0
        for answer in answers:
            if not isinstance(answer, dict):
                raise ValueError(f"train row {row_index} has a malformed crowd answer")
            answer_text = answer.get("answer")
            confidence = answer.get("answer_confidence")
            if not isinstance(answer_text, str) or confidence not in CONFIDENCE_VALUES:
                raise ValueError(f"train row {row_index} has malformed crowd fields")
            normalized_answer = normalize_text(answer_text)
            normalized_answers.add(normalized_answer)
            is_unanswerable = normalized_answer == "unanswerable"
            confidence_key = "unanswerable_response" if is_unanswerable else "other_response"
            crowd_confidence[key][confidence_key][confidence] += 1
            unanswerable_votes += int(is_unanswerable)

        answer_diversity[key].append(len(normalized_answers))
        vote_histogram[key][unanswerable_votes] += 1
        if unanswerable_votes == 5:
            agreement[key]["tie"] += 1
        elif (label == 0 and unanswerable_votes > 5) or (label == 1 and unanswerable_votes < 5):
            agreement[key]["agree"] += 1
        else:
            agreement[key]["conflict"] += 1

    mixed_groups = [group for group, values in group_labels.items() if len(values) > 1]
    mixed_group_rows = sum(group_sizes[group] for group in mixed_groups)
    result: dict[str, Any] = {
        "schema_version": 1,
        "source": "frozen VizWiz publisher-train-derived train split only",
        "train_split_sha256": source_sha256,
        "publisher_validation_or_test_annotations_loaded": False,
        "rows": len(rows),
        "labels": dict(sorted(labels.items())),
        "answer_type_by_label": {
            answer_type: dict(sorted(counts.items()))
            for answer_type, counts in sorted(answer_type_labels.items())
        },
        "unanswerable_vote_histogram_by_label": {
            key: {str(votes): vote_histogram[key][votes] for votes in range(11)}
            for key in ("0", "1")
        },
        "publisher_label_vs_strict_crowd_majority_by_label": {
            key: {name: agreement[key][name] for name in ("agree", "conflict", "tie")}
            for key in ("0", "1")
        },
        "answer_confidence_counts_by_label_and_response_type": {
            key: {
                response_type: dict(sorted(counts.items()))
                for response_type, counts in crowd_confidence[key].items()
            }
            for key in ("0", "1")
        },
        "distinct_normalized_crowd_answers_per_row_by_label": {
            key: {
                "median": _median(answer_diversity[key]),
                "histogram": {
                    str(count): Counter(answer_diversity[key])[count]
                    for count in range(1, 11)
                },
            }
            for key in ("0", "1")
        },
        "normalized_question_groups": {
            "count": len(group_labels),
            "mixed_answerability_label_groups": len(mixed_groups),
            "rows_in_mixed_label_groups": mixed_group_rows,
            "largest_group_rows": max(group_sizes.values()),
            "median_group_rows": float(statistics.median(group_sizes.values())),
            "question_text_included": False,
        },
        "raw_questions_answers_and_media_ids_included": False,
    }
    if not math.isfinite(result["normalized_question_groups"]["median_group_rows"]):
        raise ValueError("question group summary is non-finite")
    return result


def load_train_jsonl(path: Path, expected_sha256: str) -> tuple[list[dict[str, Any]], str]:
    """Load only an explicitly pinned train JSONL and reject non-train filenames."""
    if path.name.casefold() != "train.jsonl":
        raise ValueError("input must be the frozen train.jsonl file")
    actual_sha256 = _sha256(path)
    if actual_sha256 != expected_sha256:
        raise ValueError("train split SHA-256 does not match the expected pin")
    rows = []
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid train JSONL at line {line_number}") from error
            if not isinstance(row, dict):
                raise ValueError(f"train JSONL line {line_number} is not an object")
            rows.append(row)
    return rows, actual_sha256


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-jsonl", required=True, type=Path)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {args.output}")
    rows, source_sha256 = load_train_jsonl(args.train_jsonl, args.expected_sha256)
    result = summarize_train_rows(rows, source_sha256)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as target:
        json.dump(result, target, indent=2, sort_keys=True, allow_nan=False)
        target.write("\n")


if __name__ == "__main__":
    main()
