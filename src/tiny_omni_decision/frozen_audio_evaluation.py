"""Integrity gates shared by frozen audio evaluation runners."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

CONDITIONS = ("random_distractors", "hard_distractors")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def four_choice_metric_summary(
    predictions: list[dict[str, Any]],
) -> dict[str, float | int]:
    if not predictions:
        raise ValueError("cannot score an empty prediction group")
    probabilities = np.asarray([item["probabilities"] for item in predictions], dtype=np.float64)
    targets = np.asarray([int(item["target_index"]) for item in predictions], dtype=np.int64)
    if probabilities.shape != (len(targets), 4):
        raise ValueError("four-option probability matrix is required")
    if not np.isfinite(probabilities).all() or not np.allclose(
        probabilities.sum(axis=1), 1.0, atol=1e-5
    ):
        raise ValueError("probabilities must be finite and normalized")
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == targets
    target_probability = probabilities[np.arange(len(targets)), targets]
    one_hot = np.eye(4, dtype=np.float64)[targets]
    ece = 0.0
    bin_counts = []
    for index in range(15):
        low, high = index / 15, (index + 1) / 15
        mask = (confidence >= low) & (confidence < high if index < 14 else confidence <= high)
        count = int(mask.sum())
        bin_counts.append(count)
        if count:
            ece += count / len(targets) * abs(
                float(correct[mask].mean() - confidence[mask].mean())
            )
    return {
        "count": int(len(targets)),
        "accuracy": float(correct.mean()),
        "nll": float(-np.log(np.maximum(target_probability, 1e-12)).mean()),
        "brier": float(np.square(probabilities - one_hot).sum(axis=1).mean()),
        "ece_15_bins": float(ece),
        "ece_bin_counts": bin_counts,
        "query_count": int(len(targets)),
    }


def load_librispeech_other500_examples(
    dataset_dir: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load hash-pinned paired choices without importing model dependencies."""
    manifest_path = dataset_dir / "materialization-manifest.json"
    examples_path = dataset_dir / "evaluation-examples.jsonl"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "MATERIALIZED_DEVELOPMENT_EVALUATION_CANDIDATE":
        raise ValueError("dataset is not the expected source-verified development candidate")
    if (
        manifest.get("scope", {}).get("model_loaded") is not False
        or manifest.get("scope", {}).get("sealed_audit_accessed") is not False
    ):
        raise ValueError("materialization receipt indicates model or sealed-audit access")
    descriptor = manifest.get("evaluation_examples", {})
    if descriptor.get("sha256") != sha256_file(examples_path):
        raise ValueError("frozen evaluation examples hash mismatch")
    examples = [
        json.loads(line)
        for line in examples_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(examples) != 352 or len({row["id"] for row in examples}) != 352:
        raise ValueError("expected exactly 352 unique frozen target examples")
    for row in examples:
        if row.get("target_index") not in range(4):
            raise ValueError("each frozen target must use a four-option target index")
        for condition in CONDITIONS:
            options = row["options_by_condition"][condition]
            if len(options) != 4 or len(set(options)) != 4:
                raise ValueError("each condition must contain four unique options")
            if options[row["target_index"]] != row["text"]:
                raise ValueError("paired conditions disagree on the target position")
    return manifest, examples
