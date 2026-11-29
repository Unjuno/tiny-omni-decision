"""Measure how far frozen train text-pair frequencies go on Perception MCQA validation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from tiny_omni_decision.mcqa_integrity import split_unique_choice_rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_text(value: str) -> str:
    return " ".join(
        re.findall(r"\w+", unicodedata.normalize("NFKC", value).casefold(), flags=re.UNICODE)
    )


def text_pair_prior_logits(
    train_rows: list[dict[str, Any]], validation_rows: list[dict[str, Any]], *, alpha: float = 1.0
) -> tuple[np.ndarray, dict[str, int]]:
    """Score each option by a Laplace-smoothed train-only question/option correctness rate."""
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be a finite positive value")
    counts: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    for row in train_rows:
        question = normalize_text(row["question"])
        for index, option in enumerate(row["options"]):
            pair_counts = counts[(question, normalize_text(option))]
            pair_counts[0 if index == row["target"] else 1] += 1

    scores = np.zeros((len(validation_rows), 3), dtype=np.float64)
    seen_pairs = 0
    all_pairs = 3 * len(validation_rows)
    fully_seen_rows = 0
    question_seen_rows = 0
    for row_index, row in enumerate(validation_rows):
        question = normalize_text(row["question"])
        row_seen = 0
        pair_presence = []
        for option_index, option in enumerate(row["options"]):
            key = (question, normalize_text(option))
            pair_counts = counts.get(key)
            if pair_counts is None:
                positive, negative = 0, 0
            else:
                positive, negative = pair_counts
                seen_pairs += 1
                row_seen += 1
            # Smoothed log-odds are invariant to option order and sum to a categorical score.
            scores[row_index, option_index] = math.log(
                (positive + alpha) / (negative + alpha)
            )
            pair_presence.append(pair_counts is not None)
        fully_seen_rows += row_seen == 3
        question_seen_rows += any(pair_presence)
    return scores, {
        "candidate_option_pairs": all_pairs,
        "candidate_pairs_seen_in_train": seen_pairs,
        "candidate_pair_coverage": seen_pairs / all_pairs if all_pairs else 0.0,
        "validation_questions_with_all_three_pairs_seen": fully_seen_rows,
        "validation_questions_with_any_pair_seen": question_seen_rows,
    }


def categorical_metrics(logits: np.ndarray, rows: list[dict[str, Any]]) -> dict[str, Any]:
    targets = np.asarray([row["target"] for row in rows], dtype=np.int64)
    values = np.asarray(logits, dtype=np.float64)
    if values.shape != (len(rows), 3) or not len(rows) or not np.isfinite(values).all():
        raise ValueError("expected finite 3-way logits aligned with nonempty rows")
    shifted = values - values.max(axis=1, keepdims=True)
    exponential = np.exp(shifted)
    probabilities = exponential / exponential.sum(axis=1, keepdims=True)
    predictions = probabilities.argmax(axis=1)
    correct = predictions == targets
    one_hot = np.eye(3, dtype=np.float64)[targets]
    confidence = probabilities.max(axis=1)
    ece = 0.0
    for index in range(10):
        lower, upper = index / 10, (index + 1) / 10
        in_bin = (confidence >= lower) & (
            confidence <= upper if index == 9 else confidence < upper
        )
        if in_bin.any():
            ece += float(in_bin.mean()) * abs(
                float(correct[in_bin].mean()) - float(confidence[in_bin].mean())
            )
    return {
        "count": len(rows),
        "accuracy": float(correct.mean()),
        "nll": float(
            -np.log(np.maximum(probabilities[np.arange(len(rows)), targets], 1e-15)).mean()
        ),
        "brier": float(((probabilities - one_hot) ** 2).sum(axis=1).mean()),
        "ece_10": float(ece),
        "mean_confidence": float(confidence.mean()),
        "probabilities": probabilities,
        "predictions": predictions,
    }


def summarize_by_reasoning(logits: np.ndarray, rows: list[dict[str, Any]]) -> dict[str, Any]:
    result = {"overall": categorical_metrics(logits, rows)}
    reasoning_types = sorted({str(row["reasoning_type"]) for row in rows})
    for reasoning_type in reasoning_types:
        indices = [
            index for index, row in enumerate(rows) if row["reasoning_type"] == reasoning_type
        ]
        result[reasoning_type] = categorical_metrics(logits[indices], [rows[i] for i in indices])
    result["macro_reasoning"] = {
        metric: float(
            np.mean([result[reasoning_type][metric] for reasoning_type in reasoning_types])
        )
        for metric in ("accuracy", "nll", "brier", "ece_10")
    }
    result["reasoning_counts"] = {
        reasoning_type: sum(row["reasoning_type"] == reasoning_type for row in rows)
        for reasoning_type in reasoning_types
    }
    return result


def _load_split(corpus_root: Path, manifest: dict[str, Any], split: str) -> list[dict[str, Any]]:
    filename = "train.jsonl" if split == "train" else "validation.jsonl"
    path = corpus_root / filename
    record = manifest["records"][split]
    if sha256_file(path) != record["sha256"]:
        raise ValueError(f"frozen {split} file hash mismatch")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if len(rows) != record["count"]:
        raise ValueError(f"frozen {split} row count mismatch")
    return rows


def run_audit(corpus_root: Path, output: Path) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(f"fresh output directory required: {output}")
    manifest_path = corpus_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != "perception_test_video_text_mcqa_corpus_v1":
        raise ValueError("unexpected corpus format")
    train_rows, validation_rows = (
        _load_split(corpus_root, manifest, split) for split in ("train", "validation")
    )
    train_videos = {str(row["video_id"]) for row in train_rows}
    validation_videos = {str(row["video_id"]) for row in validation_rows}
    if train_videos & validation_videos:
        raise ValueError("train and validation video IDs overlap")
    train_rows, excluded_train = split_unique_choice_rows(train_rows)
    validation_rows, excluded_validation = split_unique_choice_rows(validation_rows)
    logits, coverage = text_pair_prior_logits(train_rows, validation_rows)
    metrics = summarize_by_reasoning(logits, validation_rows)
    predictions = []
    probabilities = metrics["overall"].pop("probabilities")
    predicted = metrics["overall"].pop("predictions")
    for _, value in metrics.items():
        if isinstance(value, dict):
            value.pop("probabilities", None)
            value.pop("predictions", None)
    for index, row in enumerate(validation_rows):
        predictions.append(
            {
                "sample_id": row["sample_id"],
                "video_id": row["video_id"],
                "reasoning_type": row["reasoning_type"],
                "target": row["target"],
                "prediction": int(predicted[index]),
                "probabilities": probabilities[index].tolist(),
            }
        )
    output.mkdir(parents=True)
    prediction_path = output / "validation-predictions.jsonl"
    prediction_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in predictions),
        encoding="utf-8",
    )
    summary = {
        "format": "perception_mcqa_text_pair_prior_audit_v1",
        "interpretation": (
            "Train-only smoothed text-pair memorization baseline; it has no video features, "
            "is not a neural model, and is not used for model selection."
        ),
        "alpha": 1.0,
        "input_hashes": {
            "corpus_manifest_sha256": sha256_file(manifest_path),
            "train_jsonl_sha256": manifest["records"]["train"]["sha256"],
            "validation_jsonl_sha256": manifest["records"]["validation"]["sha256"],
        },
        "train_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        "excluded_duplicate_option_rows": {
            "train": len(excluded_train),
            "validation": len(excluded_validation),
        },
        "text_pair_coverage": coverage,
        "metrics": metrics,
        "prediction_file": str(prediction_path),
        "prediction_file_sha256": sha256_file(prediction_path),
        "sealed_audit_loaded": False,
        "validation_is_blind": False,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run_audit(args.corpus_root, args.output)


if __name__ == "__main__":
    main()
