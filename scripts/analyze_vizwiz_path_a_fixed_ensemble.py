"""One-shot fixed equal-probability ensemble diagnostic for saved VizWiz outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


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
    return rows, probabilities, targets


def classification_metrics(
    probabilities: np.ndarray, targets: np.ndarray
) -> dict[str, float | None]:
    probs = np.asarray(probabilities, dtype=np.float64)
    truth = np.asarray(targets, dtype=np.int64)
    if (
        probs.ndim != 2
        or probs.shape[1] != 2
        or truth.shape != (len(probs),)
        or not len(truth)
        or not np.isfinite(probs).all()
        or np.any(probs < 0)
        or not np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
        or not np.isin(truth, [0, 1]).all()
    ):
        raise ValueError("invalid binary probability or target arrays")
    prediction = probs.argmax(axis=1)
    confidence = probs.max(axis=1)
    correct = prediction == truth
    ece = 0.0
    for lower in np.linspace(0.0, 1.0, 16)[:-1]:
        upper = lower + 1.0 / 15
        mask = (confidence > lower) & (confidence <= upper)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    one_hot = np.eye(2, dtype=np.float64)[truth]
    return {
        "accuracy": float(correct.mean()),
        "nll": float(-np.log(np.clip(probs[np.arange(len(truth)), truth], 1e-12, 1.0)).mean()),
        "brier": float(np.square(probs - one_hot).sum(axis=1).mean()),
        "ece_15": float(ece),
        "mean_confidence": float(confidence.mean()),
        "answerable_accuracy": float((prediction[truth == 1] == 1).mean())
        if np.any(truth == 1)
        else None,
        "unanswerable_accuracy": float((prediction[truth == 0] == 0).mean())
        if np.any(truth == 0)
        else None,
    }


def group_macro_metrics(
    probabilities: np.ndarray, targets: np.ndarray, groups: np.ndarray
) -> dict[str, float | int]:
    probs = np.asarray(probabilities, dtype=np.float64)
    truth = np.asarray(targets, dtype=np.int64)
    group_ids = np.asarray(groups)
    if group_ids.shape != truth.shape:
        raise ValueError("question group IDs and targets have different shapes")
    classification_metrics(probs, truth)
    unique = np.unique(group_ids)
    accuracies, nlls = [], []
    for group in unique:
        selected = group_ids == group
        group_targets = truth[selected]
        group_probs = probs[selected]
        accuracies.append(float((group_probs.argmax(axis=1) == group_targets).mean()))
        nlls.append(
            float(
                -np.log(
                    np.clip(
                        group_probs[np.arange(len(group_targets)), group_targets], 1e-12, 1.0
                    )
                ).mean()
            )
        )
    return {
        "rows": int(len(truth)),
        "question_groups": int(len(unique)),
        "macro_group_accuracy": float(np.mean(accuracies)),
        "macro_group_nll": float(np.mean(nlls)),
        "groups_accuracy_at_or_below_50pct": int(
            np.sum(np.asarray(accuracies) <= 0.5)
        ),
    }


def grouped_bootstrap_delta(
    first: np.ndarray,
    second: np.ndarray,
    targets: np.ndarray,
    groups: np.ndarray,
    *,
    seed: int = 17,
    repetitions: int = 1000,
) -> dict[str, object]:
    a = np.asarray(first, dtype=np.float64)
    b = np.asarray(second, dtype=np.float64)
    truth = np.asarray(targets, dtype=np.int64)
    group_ids = np.asarray(groups)
    if a.shape != b.shape or a.shape != (len(truth), 2) or group_ids.shape != truth.shape:
        raise ValueError("bootstrap arrays have inconsistent shapes")
    unique = np.unique(group_ids)
    if len(unique) < 2 or repetitions < 1:
        raise ValueError("bootstrap needs multiple groups and positive repetitions")
    group_rows = [np.flatnonzero(group_ids == key) for key in unique]
    rng = np.random.default_rng(seed)
    accuracy_deltas, nll_deltas = [], []
    for _ in range(repetitions):
        row_indices = np.concatenate(
            [group_rows[index] for index in rng.integers(0, len(group_rows), size=len(group_rows))]
        )
        sample_targets = truth[row_indices]
        accuracy_deltas.append(
            (a[row_indices].argmax(axis=1) == sample_targets).mean()
            - (b[row_indices].argmax(axis=1) == sample_targets).mean()
        )
        rows = np.arange(len(sample_targets))
        nll_a = -np.log(np.clip(a[row_indices][rows, sample_targets], 1e-12, 1.0)).mean()
        nll_b = -np.log(np.clip(b[row_indices][rows, sample_targets], 1e-12, 1.0)).mean()
        nll_deltas.append(nll_a - nll_b)
    return {
        "group_count": int(len(unique)),
        "repetitions": repetitions,
        "seed": seed,
        "accuracy_delta_mean": float(np.mean(accuracy_deltas)),
        "accuracy_delta_ci95": [float(x) for x in np.quantile(accuracy_deltas, [0.025, 0.975])],
        "nll_delta_mean": float(np.mean(nll_deltas)),
        "nll_delta_ci95": [float(x) for x in np.quantile(nll_deltas, [0.025, 0.975])],
    }

CONDITIONS = ("text_only", "image_only", "paired")
OPTION_ORDER = ["unanswerable", "answerable"]


def fixed_equal_probability_ensemble(
    predictions: dict[str, tuple[list[dict[str, Any]], np.ndarray, np.ndarray]],
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    """Average the three frozen probability outputs with predeclared 1/3 weights."""
    if set(predictions) != set(CONDITIONS):
        raise ValueError(f"expected exactly {CONDITIONS}")

    reference_rows: list[dict[str, Any]] | None = None
    reference_targets: np.ndarray | None = None
    probability_arrays = []
    for condition in CONDITIONS:
        rows, probabilities, targets = predictions[condition]
        if not rows or probabilities.shape != (len(rows), 2) or targets.shape != (len(rows),):
            raise ValueError(f"invalid prediction shapes for {condition}")
        if not np.isfinite(probabilities).all() or not np.allclose(
            probabilities.sum(axis=1), 1.0, atol=1e-5
        ):
            raise ValueError(f"invalid probabilities for {condition}")
        if any(row.get("condition") != condition for row in rows):
            raise ValueError(f"prediction condition mismatch for {condition}")
        if any(row.get("option_order") != OPTION_ORDER for row in rows):
            raise ValueError(f"option order mismatch for {condition}")

        identity = [
            (
                row.get("row_index"),
                row.get("question_group_sha256"),
                row.get("target"),
                row.get("option_order"),
            )
            for row in rows
        ]
        if reference_rows is None:
            reference_rows = rows
            reference_targets = targets
            reference_identity = identity
        elif identity != reference_identity or not np.array_equal(targets, reference_targets):
            raise ValueError(f"row IDs, target, or option order differ for {condition}")

        probability_arrays.append(probabilities)

    image_rows = predictions["image_only"][0]
    paired_rows = predictions["paired"][0]
    if [row.get("image_asset_sha256") for row in image_rows] != [
        row.get("image_asset_sha256") for row in paired_rows
    ]:
        raise ValueError("image-only and paired predictions use different image assets")

    assert reference_rows is not None and reference_targets is not None
    ensemble = np.mean(np.stack(probability_arrays, axis=0), axis=0)
    if not np.isfinite(ensemble).all() or not np.allclose(
        ensemble.sum(axis=1), 1.0, atol=1e-8
    ):
        raise AssertionError("fixed ensemble did not produce valid probabilities")
    return reference_rows, ensemble, reference_targets


def analyze_prediction_files(prediction_dir: Path) -> dict[str, Any]:
    filenames = {
        "text_only": "text_only-validation-predictions.jsonl",
        "image_only": "image_only-validation-predictions.jsonl",
        "paired": "paired-validation-predictions.jsonl",
    }
    predictions = {
        name: _read_predictions(prediction_dir / filename)
        for name, filename in filenames.items()
    }
    rows, ensemble, targets = fixed_equal_probability_ensemble(predictions)
    groups = np.asarray([row["question_group_sha256"] for row in rows], dtype="U64")
    result: dict[str, Any] = {
        "schema_version": 1,
        "status": "POSTHOC_EXPOSED_VALIDATION_DIAGNOSTIC",
        "method": "arithmetic mean of saved probability vectors; fixed weights 1/3 each",
        "conditions": list(CONDITIONS),
        "option_order": OPTION_ORDER,
        "rows": int(len(rows)),
        "question_groups": int(len(np.unique(groups))),
        "prediction_sha256": {
            name: _sha256(prediction_dir / filename)
            for name, filename in filenames.items()
        },
        "individual_metrics": {
            name: {
                "row_weighted": classification_metrics(predictions[name][1], targets),
                "question_group_macro": group_macro_metrics(
                    predictions[name][1], targets, groups
                ),
            }
            for name in CONDITIONS
        },
        "ensemble_metrics": {
            "row_weighted": classification_metrics(ensemble, targets),
            "question_group_macro": group_macro_metrics(ensemble, targets, groups),
        },
        "paired_group_bootstrap_ensemble_minus_paired": grouped_bootstrap_delta(
            ensemble,
            predictions["paired"][1],
            targets,
            groups,
            seed=17,
            repetitions=1000,
        ),
        "limitations": [
            "Internal validation selected checkpoints; this is not independent evaluation.",
            "Fixed posthoc fusion only; do not tune weights or promote a model from it.",
            "All readouts use the same binary target; distinct modality losses were not tested.",
        ],
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite diagnostic: {args.output}")
    result = analyze_prediction_files(args.predictions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
