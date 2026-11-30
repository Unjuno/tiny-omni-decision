"""Paired speaker-bootstrap summaries from the saved LibriSpeech transfer rows."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from scripts.pretrained_reuse.fleurs_patha_support import metric_summary
from tiny_omni_decision.dataset import sha256_file

CONDITIONS = ("random_distractors", "hard_distractors")
ARMS = (
    "oov_joint_selected",
    "oov_joint_zero_audio",
    "oov_text_only_selected",
    "prior_joint_reference",
)


def paired_speaker_bootstrap(
    left: dict[str, dict[str, Any]],
    right: dict[str, dict[str, Any]],
    *,
    replicates: int = 2_000,
    seed: int = 17,
) -> dict[str, Any]:
    if set(left) != set(right) or len(left) != 1_938:
        raise ValueError("paired model arms must contain the same 1,938 sample IDs")
    speaker_by_id = {sample_id: row["speaker_id"] for sample_id, row in left.items()}
    if any(
        row["speaker_id"] != speaker_by_id[sample_id]
        or row["target_index"] != right[sample_id]["target_index"]
        for sample_id, row in left.items()
    ):
        raise ValueError("paired model arms have mismatched speaker or target identity")
    groups: dict[str, list[str]] = defaultdict(list)
    for sample_id, speaker in speaker_by_id.items():
        groups[speaker].append(sample_id)
    speakers = sorted(groups)
    if len(speakers) != 40:
        raise ValueError("paired model arms do not have 40 speakers")
    ids = sorted(left)
    left_probabilities = np.stack([left[sample_id]["probabilities"] for sample_id in ids])
    right_probabilities = np.stack([right[sample_id]["probabilities"] for sample_id in ids])
    targets = np.asarray([left[sample_id]["target_index"] for sample_id in ids], dtype=np.int64)
    index = {sample_id: position for position, sample_id in enumerate(ids)}
    speaker_indices = {
        speaker: np.asarray([index[sample_id] for sample_id in groups[speaker]], dtype=np.int64)
        for speaker in speakers
    }
    rng = random.Random(seed)
    differences = {metric: [] for metric in ("accuracy", "nll", "brier", "ece_15")}
    for _ in range(replicates):
        chosen = [rng.choice(speakers) for _ in speakers]
        sample = np.concatenate([speaker_indices[speaker] for speaker in chosen])
        left_metrics = metric_summary(left_probabilities[sample], targets[sample])
        right_metrics = metric_summary(right_probabilities[sample], targets[sample])
        for metric in differences:
            differences[metric].append(left_metrics[metric] - right_metrics[metric])
    left_point = metric_summary(left_probabilities, targets)
    right_point = metric_summary(right_probabilities, targets)
    return {
        "left_minus_right": {
            metric: left_point[metric] - right_point[metric] for metric in differences
        },
        "percentile_95_ci": {
            metric: [float(np.quantile(series, 0.025)), float(np.quantile(series, 0.975))]
            for metric, series in differences.items()
        },
        "resampling_unit": "target speaker, paired sample IDs",
        "clusters": len(speakers),
        "replicates": replicates,
        "seed": seed,
        "limitation": (
            "Distractor text reused across target speakers may induce residual dependence."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-examples-sha256", required=True)
    parser.add_argument("--expected-predictions-sha256", required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if sha256_file(args.examples.resolve(strict=True)) != args.expected_examples_sha256:
        raise ValueError("LibriSpeech examples hash mismatch")
    if sha256_file(args.predictions.resolve(strict=True)) != args.expected_predictions_sha256:
        raise ValueError("saved predictions hash mismatch")
    examples = [json.loads(line) for line in args.examples.read_text(encoding="utf-8").splitlines()]
    expected = {row["id"]: row for row in examples}
    grouped: dict[str, dict[str, dict[str, Any]]] = {
        arm: {condition: {} for condition in CONDITIONS} for arm in ARMS
    }
    with args.predictions.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            arm, condition, sample_id = row["arm"], row["condition"], row["sample_id"]
            if arm not in ARMS or condition not in CONDITIONS or sample_id not in expected:
                raise ValueError("saved prediction has unexpected identity")
            if sample_id in grouped[arm][condition]:
                raise ValueError("duplicate saved prediction identity")
            source = expected[sample_id]
            if (
                row["target_index"] != source["target_index"]
                or row["speaker_id"] != source["speaker_id"]
                or row["chapter_id"] != source["chapter_id"]
                or row["options"] != source["options_by_condition"][condition]
            ):
                raise ValueError("saved prediction differs from frozen task manifest")
            probabilities = np.asarray(row["probabilities"], dtype=np.float64)
            if (
                probabilities.shape != (4,)
                or not np.isfinite(probabilities).all()
                or np.any(probabilities < 0)
                or not np.isclose(probabilities.sum(), 1.0, atol=1e-5)
            ):
                raise ValueError("invalid saved probability vector")
            grouped[arm][condition][sample_id] = {
                **row,
                "probabilities": probabilities,
            }
    if any(
        len(grouped[arm][condition]) != len(expected)
        for arm in ARMS
        for condition in CONDITIONS
    ):
        raise ValueError("saved predictions do not cover the full fixed cohort")
    metrics = {}
    for arm in ARMS:
        metrics[arm] = {}
        for condition in CONDITIONS:
            rows = grouped[arm][condition]
            ids = sorted(rows)
            metrics[arm][condition] = metric_summary(
                np.stack([rows[sample_id]["probabilities"] for sample_id in ids]),
                np.asarray([rows[sample_id]["target_index"] for sample_id in ids]),
            )
    comparisons = {
        "new_joint_minus_prior_joint": ("oov_joint_selected", "prior_joint_reference"),
        "new_joint_minus_zero_audio": ("oov_joint_selected", "oov_joint_zero_audio"),
        "new_joint_minus_text_only": ("oov_joint_selected", "oov_text_only_selected"),
    }
    paired = {
        comparison: {
            condition: paired_speaker_bootstrap(
                grouped[left_arm][condition], grouped[right_arm][condition]
            )
            for condition in CONDITIONS
        }
        for comparison, (left_arm, right_arm) in comparisons.items()
    }
    report = {
        "status": "saved_librispeech_prediction_analysis_complete",
        "scope": (
            "saved exposed dev-clean predictions only; no model/media load, refit, or selection"
        ),
        "input_sha256": {
            "examples": sha256_file(args.examples),
            "predictions": sha256_file(args.predictions),
        },
        "metrics": metrics,
        "paired_speaker_bootstrap": paired,
        "sealed_audit_accessed": False,
        "official_librispeech_test_accessed": False,
        "model_loaded_or_fitted": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
