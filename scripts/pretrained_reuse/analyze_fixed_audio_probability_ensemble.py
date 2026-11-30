"""Evaluate a predeclared 50:50 probability mixture on saved audio predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from scripts.pretrained_reuse.analyze_librispeech_transfer_predictions import (
    CONDITIONS,
    paired_speaker_bootstrap,
)
from scripts.pretrained_reuse.fleurs_patha_support import metric_summary

LEFT_ARM = "oov_joint_selected"
RIGHT_ARM = "prior_joint_reference"
ENSEMBLE = "fixed_50_50_probability_mean"
ARMS = (LEFT_ARM, RIGHT_ARM)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def combine_paired_rows(
    left: dict[str, dict[str, Any]], right: dict[str, dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    if set(left) != set(right) or len(left) != 1_938:
        raise ValueError("both arms must contain the same 1,938 sample IDs")
    combined: dict[str, dict[str, Any]] = {}
    for sample_id, left_row in left.items():
        right_row = right[sample_id]
        for field in ("speaker_id", "chapter_id", "target_index", "options"):
            if left_row[field] != right_row[field]:
                raise ValueError(f"paired predictions disagree on {field}: {sample_id}")
        left_p = np.asarray(left_row["probabilities"], dtype=np.float64)
        right_p = np.asarray(right_row["probabilities"], dtype=np.float64)
        if (
            left_p.shape != (4,)
            or right_p.shape != (4,)
            or not np.isfinite(left_p).all()
            or not np.isfinite(right_p).all()
            or np.any(left_p < 0)
            or np.any(right_p < 0)
            or not np.isclose(left_p.sum(), 1.0, atol=1e-5)
            or not np.isclose(right_p.sum(), 1.0, atol=1e-5)
        ):
            raise ValueError(f"invalid probability vector: {sample_id}")
        probabilities = 0.5 * (left_p + right_p)
        combined[sample_id] = {
            **left_row,
            "probabilities": probabilities,
            "prediction_index": int(probabilities.argmax()),
        }
    return combined


def analyze_predictions(path: Path, *, replicates: int = 2_000, seed: int = 17) -> dict[str, Any]:
    grouped: dict[str, dict[str, dict[str, dict[str, Any]]]] = {
        arm: {condition: {} for condition in CONDITIONS} for arm in ARMS
    }
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            arm, condition, sample_id = row["arm"], row["condition"], row["sample_id"]
            if arm not in ARMS or condition not in CONDITIONS:
                continue
            if sample_id in grouped[arm][condition]:
                raise ValueError(f"duplicate saved prediction: {arm}/{condition}/{sample_id}")
            grouped[arm][condition][sample_id] = row

    metrics: dict[str, dict[str, Any]] = {ENSEMBLE: {}}
    paired: dict[str, Any] = {}
    ensemble_rows: dict[str, dict[str, dict[str, Any]]] = {}
    for condition in CONDITIONS:
        left, right = (grouped[arm][condition] for arm in ARMS)
        combined = combine_paired_rows(left, right)
        ensemble_rows[condition] = combined
        ids = sorted(combined)
        probabilities = np.stack([combined[sample_id]["probabilities"] for sample_id in ids])
        targets = np.asarray([combined[sample_id]["target_index"] for sample_id in ids])
        metrics[ENSEMBLE][condition] = metric_summary(probabilities, targets)
        paired[condition] = {
            f"ensemble_minus_{arm}": paired_speaker_bootstrap(
                combined,
                grouped[arm][condition],
                replicates=replicates,
                seed=seed,
            )
            for arm in ARMS
        }
    return {
        "status": "fixed_posthoc_probability_ensemble_diagnostic_complete",
        "scope": (
            "previously exposed LibriSpeech dev-clean predictions; exploratory only; "
            "no model or checkpoint was loaded, fitted, calibrated, or selected"
        ),
        "combination": {
            "left_arm": LEFT_ARM,
            "right_arm": RIGHT_ARM,
            "rule": "arithmetic mean of the two saved four-option probability vectors",
            "weights": [0.5, 0.5],
            "temperature_or_calibration_fit": False,
            "selection_claim": False,
        },
        "input": {"path": str(path), "sha256": sha256_file(path)},
        "metrics": metrics,
        "paired_speaker_bootstrap": {
            "unit": "target speaker, paired sample IDs",
            "replicates": replicates,
            "seed": seed,
            "interval": "percentile 95%",
            "comparisons": paired,
        },
        "cohort": {condition: len(rows) for condition, rows in ensemble_rows.items()},
        "sealed_audit_accessed": False,
        "official_librispeech_test_accessed": False,
        "gpu_used": False,
        "limitation": (
            "The public dev-clean predictions were already observed; this post-hoc fixed "
            "mixture cannot establish blind generalization or justify model selection."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-predictions-sha256", required=True)
    parser.add_argument("--replicates", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if sha256_file(args.predictions.resolve(strict=True)) != args.expected_predictions_sha256:
        raise ValueError("saved predictions hash mismatch")
    result = analyze_predictions(args.predictions, replicates=args.replicates, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "metrics": result["metrics"]}, indent=2))


if __name__ == "__main__":
    main()
