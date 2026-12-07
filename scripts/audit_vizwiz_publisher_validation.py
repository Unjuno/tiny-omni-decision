"""Create an aggregate-only audit of the official VizWiz publisher validation set."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scripts.audit_vizwiz_train_annotations import (
    _answerability_vote_summary,
    normalize_text,
)

PINNED_TRAIN_JSONL_SHA256 = (
    "7526cfeec4dd6c35ffec18816a421ea1ecb1fb12a6ca364c5b97834fc6230738"
)
PINNED_VALIDATION_JSON_SHA256 = (
    "f96a6a42da56fa067d023ec25a841df840d6c5989b1b0e7b0e6f0d269c617ab7"
)
PINNED_DEVELOPMENT_VALIDATION_JSONL_SHA256 = (
    "bccc5c4c92d322b6d4ee1bf56429a779e2b563b4a115979c913eb500049e414e"
)
PINNED_ANNOTATIONS_ZIP_SHA256 = (
    "dbc32fc1e3f1b1039aea906030d569d6c238b4ddb2eea5e3453a6a565c829ec9"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_train_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if not rows:
        raise ValueError("frozen train split is empty")
    return rows


def _distribution(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    return dict(sorted(Counter(str(row[key]) for row in rows).items()))


def _classification_summary(
    rows: list[dict[str, Any]], predictions: list[int]
) -> dict[str, Any]:
    if not rows:
        return {"rows": 0, "accuracy": None, "balanced_accuracy": None}
    counts = Counter(
        (int(row["answerable"]), prediction)
        for row, prediction in zip(rows, predictions, strict=True)
    )
    tn, fp = counts[(0, 0)], counts[(0, 1)]
    fn, tp = counts[(1, 0)], counts[(1, 1)]
    negatives, positives = tn + fp, fn + tp
    return {
        "rows": len(rows),
        "accuracy": (tn + tp) / len(rows),
        "balanced_accuracy": (
            (tn / negatives + tp / positives) / 2 if negatives and positives else None
        ),
        "confusion_tn_fp_fn_tp": [tn, fp, fn, tp],
    }


def audit_rows(
    train_rows: list[dict[str, Any]],
    validation_rows: list[dict[str, Any]],
    development_validation_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if not train_rows or not validation_rows:
        raise ValueError("train and publisher validation must both be non-empty")
    for row in train_rows + validation_rows:
        if (
            not isinstance(row.get("question"), str)
            or not isinstance(row.get("image"), str)
            or type(row.get("answerable")) is not int
            or row["answerable"] not in (0, 1)
            or row.get("answer_type") not in {"other", "yes/no", "number", "unanswerable"}
            or not isinstance(row.get("answers"), list)
            or len(row["answers"]) != 10
        ):
            raise ValueError("invalid VizWiz annotation row")

    train_question_labels: dict[str, Counter[int]] = defaultdict(Counter)
    for row in train_rows:
        train_question_labels[normalize_text(row["question"])][row["answerable"]] += 1
    train_prior = Counter(row["answerable"] for row in train_rows).most_common(1)[0][0]
    predictions = []
    for row in validation_rows:
        question_counts = train_question_labels.get(normalize_text(row["question"]))
        if not question_counts or question_counts[0] == question_counts[1]:
            predictions.append(train_prior)
        else:
            predictions.append(question_counts.most_common(1)[0][0])

    question_overlap = set(train_question_labels)
    image_overlap = {row["image"] for row in train_rows} & {
        row["image"] for row in validation_rows
    }
    vote_counts: Counter[int] = Counter()
    vote_status: Counter[str] = Counter()
    for row in validation_rows:
        unanswerable_votes, status = _answerability_vote_summary(
            row["answerable"], row["answers"]
        )
        vote_counts[unanswerable_votes] += 1
        vote_status[status] += 1

    overlapping_rows = [
        row for row in validation_rows if normalize_text(row["question"]) in question_overlap
    ]
    development_validation_rows = development_validation_rows or []
    development_questions = {
        normalize_text(row["question"]) for row in development_validation_rows
    }
    development_images = {
        row["image"] for row in development_validation_rows
    }
    validation_questions = {
        normalize_text(row["question"]) for row in validation_rows
    }
    validation_images = {row["image"] for row in validation_rows}
    return {
        "train": {
            "rows": len(train_rows),
            "answer_type": _distribution(train_rows, "answer_type"),
            "answerable": _distribution(train_rows, "answerable"),
            "unique_images": len({row["image"] for row in train_rows}),
            "unique_normalized_questions": len(question_overlap),
        },
        "publisher_validation": {
            "rows": len(validation_rows),
            "answer_type": _distribution(validation_rows, "answer_type"),
            "answerable": _distribution(validation_rows, "answerable"),
            "unique_images": len({row["image"] for row in validation_rows}),
            "unique_normalized_questions": len(
                {normalize_text(row["question"]) for row in validation_rows}
            ),
            "answerability_vote_status": dict(sorted(vote_status.items())),
            "unanswerable_vote_count": {
                str(key): value for key, value in sorted(vote_counts.items())
            },
        },
        "cross_split": {
            "train_image_filename_overlap": len(image_overlap),
            "normalized_question_type_overlap": len(
                question_overlap & validation_questions
            ),
            "validation_rows_with_train_question": len(overlapping_rows),
            "validation_rows_with_unseen_question": len(validation_rows)
            - len(overlapping_rows),
            "development_validation": {
                "rows": len(development_validation_rows),
                "image_filename_overlap": len(development_images & validation_images),
                "normalized_question_type_overlap": len(
                    development_questions & validation_questions
                ),
                "publisher_validation_rows_with_development_question": sum(
                    normalize_text(row["question"]) in development_questions
                    for row in validation_rows
                ),
            },
        },
        "question_only_training_majority_baseline": {
            "fallback_train_prior": train_prior,
            "all_validation": _classification_summary(validation_rows, predictions),
            "overlapping_question_rows": _classification_summary(
                overlapping_rows,
                [
                    prediction
                    for row, prediction in zip(validation_rows, predictions, strict=True)
                    if normalize_text(row["question"]) in question_overlap
                ],
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--development-validation-jsonl", type=Path, required=True)
    parser.add_argument("--publisher-val-json", type=Path, required=True)
    parser.add_argument("--annotations-zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite audit output: {args.output}")
    pins = {
        "train_jsonl": (args.train_jsonl, PINNED_TRAIN_JSONL_SHA256),
        "development_validation_jsonl": (
            args.development_validation_jsonl,
            PINNED_DEVELOPMENT_VALIDATION_JSONL_SHA256,
        ),
        "publisher_val_json": (
            args.publisher_val_json,
            PINNED_VALIDATION_JSON_SHA256,
        ),
        "annotations_zip": (args.annotations_zip, PINNED_ANNOTATIONS_ZIP_SHA256),
    }
    for name, (path, expected) in pins.items():
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f"{name} SHA-256 mismatch: {actual}")
    train_rows = load_train_jsonl(args.train_jsonl)
    development_validation_rows = load_train_jsonl(
        args.development_validation_jsonl
    )
    validation_rows = json.loads(args.publisher_val_json.read_text(encoding="utf-8"))
    result = {
        "scope": "aggregate metadata only; no images, publisher test, or sealed audit",
        "sha256": {name: expected for name, (_, expected) in pins.items()},
        **audit_rows(train_rows, validation_rows, development_validation_rows),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
