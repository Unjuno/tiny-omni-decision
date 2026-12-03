"""Cluster-bootstrap fixed LibriSpeech metrics by hard-negative donor component."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from scripts.pretrained_reuse.audit_librispeech_train_choice_bias import sha256_file
from scripts.pretrained_reuse.fleurs_patha_support import metric_summary

VALIDATION_SHA256 = "275216551a02203bc9159ebd2cc1046d7a0160203ee66c17f36ed6e6f146838c"
PREDICTIONS_SHA256 = "a3fa212fb8cf63a211cb0b258090d1062837c79be987937831789e3d0e046068"
CHECKPOINT_SHA256 = "24ec19cb7e590d5c0243b1e4885c663356401f0bbf73ca6f0487cace348e5f77"
CONDITION = "exact_wordcount_hard"


def _component_labels(rows: list[dict[str, Any]]) -> tuple[list[str], dict[str, int]]:
    parents: dict[str, str] = {}

    def find(value: str) -> str:
        parents.setdefault(value, value)
        if parents[value] != value:
            parents[value] = find(parents[value])
        return parents[value]

    def union(left: str, right: str) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parents[right_root] = left_root

    for row in rows:
        sample_id = str(row["sample_id"])
        donor_ids = row["distractor_ids_by_condition"][CONDITION]
        if len(donor_ids) != 3 or len(set(donor_ids)) != 3 or sample_id in donor_ids:
            raise ValueError(f"invalid donor identities for {sample_id}")
        for donor_id in donor_ids:
            union(sample_id, str(donor_id))

    labels = [find(str(row["sample_id"])) for row in rows]
    sizes = Counter(labels)
    return labels, dict(sizes)


def audit(
    *,
    validation_path: Path,
    predictions_path: Path,
    checkpoint_path: Path,
    replicates: int = 2_000,
    seed: int = 1_701,
) -> dict[str, Any]:
    expected = {
        "validation": (validation_path, VALIDATION_SHA256),
        "predictions": (predictions_path, PREDICTIONS_SHA256),
        "checkpoint": (checkpoint_path, CHECKPOINT_SHA256),
    }
    hashes = {name: sha256_file(path) for name, (path, _) in expected.items()}
    mismatches = {
        name: {"expected": digest, "observed": hashes[name]}
        for name, (_, digest) in expected.items()
        if hashes[name] != digest
    }
    if mismatches:
        raise ValueError(f"fixed input hash mismatch: {mismatches}")
    if replicates < 1:
        raise ValueError("replicates must be positive")

    validation = [
        json.loads(line)
        for line in validation_path.read_text(encoding="utf-8").splitlines()
    ]
    predictions = [
        json.loads(line)
        for line in predictions_path.read_text(encoding="utf-8").splitlines()
    ]
    predictions = [row for row in predictions if row.get("condition") == CONDITION]
    if len(validation) != 3_467 or len(predictions) != len(validation):
        raise ValueError("fixed validation or prediction count mismatch")
    for index, (source, prediction) in enumerate(zip(validation, predictions, strict=True)):
        if (
            prediction.get("sample_id") != source.get("sample_id")
            or prediction.get("target_index") != source.get("target_index")
            or len(prediction.get("probabilities", [])) != 4
            or prediction.get("correct")
            != (prediction.get("prediction_index") == prediction.get("target_index"))
        ):
            raise ValueError(f"prediction identity/target mismatch at row {index}")

    probabilities = np.asarray([row["probabilities"] for row in predictions], dtype=np.float64)
    targets = np.asarray([row["target_index"] for row in predictions], dtype=np.int64)
    if probabilities.shape != (len(validation), 4) or not np.isfinite(probabilities).all():
        raise ValueError("invalid fixed probability matrix")
    labels, component_sizes = _component_labels(validation)
    components = sorted(component_sizes)
    by_component = {
        component: np.flatnonzero(np.asarray(labels) == component) for component in components
    }
    point = metric_summary(probabilities, targets)
    metric_names = ("accuracy", "nll", "brier", "ece_15")
    draws = {key: np.empty(replicates, dtype=np.float64) for key in metric_names}
    rng = np.random.default_rng(seed)
    for replicate in range(replicates):
        sampled = rng.choice(components, size=len(components), replace=True)
        indices = np.concatenate([by_component[component] for component in sampled])
        metrics = metric_summary(probabilities[indices], targets[indices])
        for key in draws:
            draws[key][replicate] = float(metrics[key])

    intervals = {
        key: [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]
        for key, values in draws.items()
    }
    return {
        "schema_version": 1,
        "audit_id": "librispeech-exact-length-donor-component-bootstrap-20261203",
        "status": "COMPLETE_DEVELOPMENT_VALIDATION_UNCERTAINTY_DIAGNOSTIC",
        "condition": CONDITION,
        "point_metrics": point,
        "cluster_bootstrap_95_percentile_intervals": intervals,
        "bootstrap": {
            "unit": "donor-connected component",
            "component_count": len(components),
            "largest_component_rows": max(component_sizes.values()),
            "resamples": replicates,
            "seed": seed,
        },
        "inputs_sha256": hashes,
        "limitations": [
            "The validation set was used for checkpoint selection and is exposed.",
            "Intervals describe donor-component resampling variability only; they do not correct "
            "selection bias.",
            "Donor connectivity is a structural dependence proxy, not proof of statistical "
            "independence.",
            "No new model inference, training, calibration, or sealed-audit access occurred.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=1_701)
    args = parser.parse_args()
    if args.output_json.exists():
        raise FileExistsError(args.output_json)
    result = audit(
        validation_path=args.validation,
        predictions_path=args.predictions,
        checkpoint_path=args.checkpoint,
        replicates=args.replicates,
        seed=args.seed,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
