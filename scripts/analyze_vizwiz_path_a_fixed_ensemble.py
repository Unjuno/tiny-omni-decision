"""One-shot fixed equal-probability ensemble diagnostic for saved VizWiz outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from scripts.analyze_vizwiz_path_a_predictions import _read_predictions, _sha256
from tiny_omni_decision.vizwiz_path_a import (
    classification_metrics,
    group_macro_metrics,
    grouped_bootstrap_delta,
)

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
