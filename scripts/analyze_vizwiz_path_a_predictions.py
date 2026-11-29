"""Posthoc row- and question-group-weighted analysis of fixed VizWiz predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from tiny_omni_decision.vizwiz_path_a import (
    classification_metrics,
    group_macro_metrics,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_predictions(path: Path) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if not rows:
        raise ValueError(f"empty prediction file: {path}")
    probabilities = np.asarray([row["probabilities"] for row in rows], dtype=np.float64)
    targets = np.asarray(
        [1 if row["target"] == "answerable" else 0 for row in rows], dtype=np.int64
    )
    classification_metrics(probabilities, targets)
    return rows, probabilities, targets


def _prediction_summary(
    rows: list[dict[str, Any]], probabilities: np.ndarray, targets: np.ndarray
) -> dict[str, Any]:
    groups = np.asarray([row["question_group_sha256"] for row in rows], dtype="U64")
    return {
        "row_weighted": classification_metrics(probabilities, targets),
        "question_group_macro": group_macro_metrics(probabilities, targets, groups),
    }


def _group_data_summary(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as values:
        group_ids = values["question_group_sha256"]
        labels = values["target"]
    unique, inverse, counts = np.unique(group_ids, return_inverse=True, return_counts=True)
    positive = np.bincount(inverse, weights=labels, minlength=len(unique))
    mixed = (positive > 0) & (positive < counts)
    row_count = len(labels)
    return {
        "rows": int(row_count),
        "question_groups": int(len(unique)),
        "largest_question_group": int(counts.max()),
        "row_weighted_effective_group_count": float(row_count**2 / np.square(counts).sum()),
        "repeated_question_groups": int(np.sum(counts > 1)),
        "groups_with_mixed_answerability_labels": int(mixed.sum()),
    }


def analyze_runs(
    *,
    feature_dir: Path,
    row_uniform_dir: Path,
    group_uniform_dir: Path,
) -> dict[str, Any]:
    row_result = json.loads((row_uniform_dir / "result.json").read_text(encoding="utf-8"))
    group_result = json.loads(
        (group_uniform_dir / "result.json").read_text(encoding="utf-8")
    )
    expected_feature_hash = _sha256(feature_dir / "feature-metadata.json")
    if (
        row_result.get("feature_metadata_sha256") != expected_feature_hash
        or group_result.get("feature_metadata_sha256") != expected_feature_hash
    ):
        raise ValueError("prediction runs do not use the same pinned feature cache")
    if group_result.get("sampling_policy") != "question_group_uniform":
        raise ValueError("group-weighted comparison has the wrong sampling policy")
    if row_result.get("sampling_policy") != "row_uniform":
        raise ValueError("control run has the wrong sampling policy")

    prediction_files = {
        "text_only": row_uniform_dir / "text_only-validation-predictions.jsonl",
        "image_only": row_uniform_dir / "image_only-validation-predictions.jsonl",
        "paired_row_uniform": row_uniform_dir / "paired-validation-predictions.jsonl",
        "paired_row_uniform_zero_image": (
            row_uniform_dir / "paired-zero-image-predictions.jsonl"
        ),
        "paired_row_uniform_shuffled_image": (
            row_uniform_dir / "paired-shuffled-image-predictions.jsonl"
        ),
        "paired_question_group_uniform": (
            group_uniform_dir / "paired-validation-predictions.jsonl"
        ),
        "paired_question_group_uniform_zero_image": (
            group_uniform_dir / "paired-zero-image-predictions.jsonl"
        ),
        "paired_question_group_uniform_shuffled_image": (
            group_uniform_dir / "paired-shuffled-image-predictions.jsonl"
        ),
    }
    predictions = {}
    row_identity = None
    for name, path in prediction_files.items():
        records, probabilities, targets = _read_predictions(path)
        identity = [
            (row["row_index"], row["question_group_sha256"], row["target"])
            for row in records
        ]
        if row_identity is None:
            row_identity = identity
        elif identity != row_identity:
            raise ValueError(f"prediction row order differs in {path.name}")
        group_ids = np.asarray([row["question_group_sha256"] for row in records], dtype="U64")
        predictions[name] = {
            **_prediction_summary(records, probabilities, targets),
            "prediction_sha256": _sha256(path),
            "rows": int(len(records)),
            "question_groups": int(len(np.unique(group_ids))),
        }

    with np.load(feature_dir / "validation-rows.npz", allow_pickle=False) as values:
        targets = values["target"]
        groups = values["question_group_sha256"]
    if row_identity is None or len(row_identity) != len(targets):
        raise ValueError("prediction rows differ from the frozen validation features")
    if not np.array_equal(
        np.asarray([1 if row[2] == "answerable" else 0 for row in row_identity]), targets
    ):
        raise ValueError("prediction targets differ from the frozen validation features")
    if not np.array_equal(
        np.asarray([row[1] for row in row_identity], dtype="U64"), groups
    ):
        raise ValueError("prediction question groups differ from the frozen validation features")

    return {
        "schema_version": 1,
        "status": "POSTHOC_VALIDATION_ANALYSIS",
        "selection_used_only_internal_validation": True,
        "publisher_validation_or_test_annotations_loaded": False,
        "feature_metadata_sha256": expected_feature_hash,
        "feature_cache_path": str(feature_dir),
        "row_uniform_result_sha256": _sha256(row_uniform_dir / "result.json"),
        "question_group_uniform_result_sha256": _sha256(group_uniform_dir / "result.json"),
        "sampling_group_stats": {
            "train": _group_data_summary(feature_dir / "train-rows.npz"),
            "validation": _group_data_summary(feature_dir / "validation-rows.npz"),
        },
        "predictions": predictions,
        "interpretation": (
            "Validation was used for best-checkpoint selection; these metrics and group bootstrap "
            "results are development diagnostics, not an independent audit."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--row-uniform", type=Path, required=True)
    parser.add_argument("--group-uniform", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite analysis: {args.output}")
    result = analyze_runs(
        feature_dir=args.features,
        row_uniform_dir=args.row_uniform,
        group_uniform_dir=args.group_uniform,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
