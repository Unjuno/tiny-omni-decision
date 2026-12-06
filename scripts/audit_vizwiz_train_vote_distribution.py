"""Summarize VizWiz train crowd-vote ambiguity without emitting row content."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PINNED_TRAIN_JSONL_SHA256 = "7526cfeec4dd6c35ffec18816a421ea1ecb1fb12a6ca364c5b97834fc6230738"
PINNED_SPLIT_MANIFEST_SHA256 = "86d065c347e0d1db4f6c093f118d90205c41a05806b192e1a7ff5fc6b8a7964f"
ALLOWED_ANSWER_TYPES = {"other", "yes/no", "number", "unanswerable"}


def _normalize_answer(value: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", value).casefold()).strip()


def _binary_entropy(votes: int, total: int) -> float:
    probability = votes / total
    if probability in {0.0, 1.0}:
        return 0.0
    return -probability * math.log2(probability) - (1 - probability) * math.log2(
        1 - probability
    )


def summarize_train_votes(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate binary crowd-vote disagreement by task type and publisher label."""
    if not rows:
        raise ValueError("train split is empty")

    cells: dict[tuple[str, int], list[int]] = defaultdict(list)
    histogram: dict[tuple[str, int], Counter[int]] = defaultdict(Counter)
    for row in rows:
        answer_type = row.get("answer_type")
        label = row.get("answerable")
        answers = row.get("answers")
        if answer_type not in ALLOWED_ANSWER_TYPES:
            raise ValueError("invalid or missing answer_type")
        if label not in (0, 1) or not isinstance(answers, list) or len(answers) != 10:
            raise ValueError("expected binary label and exactly ten crowd answers")
        unanswerable_votes = sum(
            _normalize_answer(answer.get("answer", "")) == "unanswerable"
            for answer in answers
            if isinstance(answer, dict)
        )
        if any(not isinstance(answer, dict) for answer in answers):
            raise ValueError("invalid crowd answer record")
        key = (answer_type, label)
        cells[key].append(unanswerable_votes)
        histogram[key][unanswerable_votes] += 1

    by_task_and_label: dict[str, dict[str, Any]] = {}
    for (answer_type, label), votes in sorted(cells.items()):
        key = f"{answer_type}|{'answerable' if label else 'unanswerable'}"
        count = len(votes)
        unanswerable = sum(value > 5 for value in votes)
        answerable = sum(value < 5 for value in votes)
        ties = sum(value == 5 for value in votes)
        by_task_and_label[key] = {
            "rows": count,
            "crowd_strict_majority_supports_publisher_label": (
                answerable if label else unanswerable
            ),
            "crowd_strict_majority_conflicts_with_publisher_label": (
                unanswerable if label else answerable
            ),
            "crowd_ties": ties,
            "mean_binary_vote_entropy_bits": sum(
                _binary_entropy(value, 10) for value in votes
            )
            / count,
            "unanswerable_vote_count_histogram": {
                str(value): histogram[(answer_type, label)].get(value, 0)
                for value in range(11)
            },
        }

    return {
        "schema_version": 1,
        "scope": {
            "train_split_only": True,
            "publisher_validation_or_test_loaded": False,
            "media_pixels_loaded": False,
            "model_predictions_loaded": False,
            "labels_changed_or_rows_removed": False,
            "raw_text_or_ids_emitted": False,
        },
        "rows": len(rows),
        "by_answer_type_and_publisher_label": by_task_and_label,
        "interpretation": (
            "Crowd votes are a consistency diagnostic, not independent adjudication "
            "of visual answerability or proof that the publisher label is wrong."
        ),
    }


def load_pinned_train_jsonl(path: Path) -> tuple[list[dict[str, Any]], str]:
    if path.name != "train.jsonl":
        raise ValueError("only the frozen train.jsonl split is accepted")
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != PINNED_TRAIN_JSONL_SHA256:
        raise ValueError("train split SHA-256 does not match the frozen source")
    rows = [json.loads(line) for line in payload.decode("utf-8").splitlines() if line]
    return rows, digest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Aggregate train-only VizWiz crowd-vote ambiguity by answer type."
    )
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows, digest = load_pinned_train_jsonl(args.train_jsonl)
    summary = summarize_train_votes(rows)
    summary["train_jsonl_sha256"] = digest
    summary["split_manifest_sha256"] = PINNED_SPLIT_MANIFEST_SHA256
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
