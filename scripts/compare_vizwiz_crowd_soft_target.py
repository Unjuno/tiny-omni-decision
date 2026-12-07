"""Compare hard-label and crowd-vote-soft Path A predictions on fixed VizWiz IDs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from tiny_omni_decision.vizwiz_crowd_targets import crowd_vote_metrics

BOOTSTRAP_REPETITIONS = 2_000
BOOTSTRAP_SEED = 17


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_predictions(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if not rows:
        raise ValueError(f"prediction file is empty: {path.name}")
    return rows


def _metrics(probabilities: np.ndarray, targets: np.ndarray, crowd_votes: np.ndarray) -> dict:
    probs = np.asarray(probabilities, dtype=np.float64)
    truth = np.asarray(targets, dtype=np.int64)
    if (
        probs.ndim != 2
        or probs.shape[1] != 2
        or truth.shape != (len(probs),)
        or len(truth) == 0
        or not np.isfinite(probs).all()
        or np.any(probs < 0)
        or not np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
        or not np.isin(truth, [0, 1]).all()
    ):
        raise ValueError("invalid binary probability or target arrays")
    predicted = probs.argmax(axis=1)
    confidence = probs.max(axis=1)
    correct = predicted == truth
    ece = 0.0
    for lower in np.linspace(0.0, 1.0, 16)[:-1]:
        upper = lower + 1.0 / 15
        selected = (confidence > lower) & (confidence <= upper)
        if selected.any():
            ece += selected.mean() * abs(correct[selected].mean() - confidence[selected].mean())
    one_hot = np.eye(2, dtype=np.float64)[truth]
    return {
        "publisher_binary": {
            "accuracy": float(correct.mean()),
            "nll": float(
                -np.log(np.clip(probs[np.arange(len(truth)), truth], 1e-12, 1.0)).mean()
            ),
            "brier": float(np.square(probs - one_hot).sum(axis=1).mean()),
            "ece_15": float(ece),
            "mean_confidence": float(confidence.mean()),
            "answerable_accuracy": float((predicted[truth == 1] == 1).mean())
            if np.any(truth == 1)
            else None,
            "unanswerable_accuracy": float((predicted[truth == 0] == 0).mean())
            if np.any(truth == 0)
            else None,
        },
        **crowd_vote_metrics(probs, crowd_votes),
    }


def _grouped_delta(
    candidate: np.ndarray,
    baseline: np.ndarray,
    targets: np.ndarray,
    votes: np.ndarray,
    groups: np.ndarray,
) -> dict[str, Any]:
    unique_groups = np.unique(groups)
    if len(unique_groups) < 2:
        raise ValueError("paired bootstrap requires multiple question groups")
    rows_by_group = [np.flatnonzero(groups == key) for key in unique_groups]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    values = np.empty((BOOTSTRAP_REPETITIONS, 5), dtype=np.float64)
    for replicate in range(BOOTSTRAP_REPETITIONS):
        chosen_groups = rng.integers(0, len(rows_by_group), size=len(rows_by_group))
        indices = np.concatenate([rows_by_group[index] for index in chosen_groups])
        target = targets[indices]
        truth_vote = 1.0 - votes[indices].astype(np.float64) / 10.0
        p_candidate = candidate[indices]
        p_baseline = baseline[indices]
        candidate_class = p_candidate.argmax(axis=1)
        baseline_class = p_baseline.argmax(axis=1)
        candidate_nll = -np.log(np.clip(p_candidate[np.arange(len(indices)), target], 1e-12, 1.0))
        baseline_nll = -np.log(np.clip(p_baseline[np.arange(len(indices)), target], 1e-12, 1.0))
        candidate_brier = np.square(p_candidate - np.eye(2)[target]).sum(axis=1)
        baseline_brier = np.square(p_baseline - np.eye(2)[target]).sum(axis=1)
        candidate_soft_ce = -(
            truth_vote * np.log(np.clip(p_candidate[:, 1], 1e-12, 1.0))
            + (1.0 - truth_vote) * np.log(np.clip(p_candidate[:, 0], 1e-12, 1.0))
        )
        baseline_soft_ce = -(
            truth_vote * np.log(np.clip(p_baseline[:, 1], 1e-12, 1.0))
            + (1.0 - truth_vote) * np.log(np.clip(p_baseline[:, 0], 1e-12, 1.0))
        )
        values[replicate] = [
            (candidate_class == target).mean() - (baseline_class == target).mean(),
            candidate_nll.mean() - baseline_nll.mean(),
            candidate_brier.mean() - baseline_brier.mean(),
            candidate_soft_ce.mean() - baseline_soft_ce.mean(),
            (np.square(p_candidate[:, 1] - truth_vote).mean())
            - (np.square(p_baseline[:, 1] - truth_vote).mean()),
        ]
    names = ("accuracy", "publisher_nll", "publisher_brier", "crowd_vote_ce", "crowd_vote_brier")
    return {
        "unit": "normalized_question_group",
        "group_count": int(len(unique_groups)),
        "repetitions": BOOTSTRAP_REPETITIONS,
        "seed": BOOTSTRAP_SEED,
        "candidate_minus_baseline": {
            name: {
                "mean": float(values[:, column].mean()),
                "ci95": [float(value) for value in np.quantile(values[:, column], [0.025, 0.975])],
            }
            for column, name in enumerate(names)
        },
    }


def compare_runs(
    *, baseline_dir: Path, candidate_dir: Path, feature_dir: Path, output_path: Path
) -> dict[str, Any]:
    for path in (baseline_dir, candidate_dir, feature_dir):
        if not path.is_dir():
            raise ValueError(f"required input directory is missing: {path}")
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite analysis: {output_path}")

    baseline_result_path = baseline_dir / "result.json"
    candidate_result_path = candidate_dir / "result.json"
    baseline_result = json.loads(baseline_result_path.read_text(encoding="utf-8"))
    candidate_result = json.loads(candidate_result_path.read_text(encoding="utf-8"))
    feature_meta_path = feature_dir / "feature-metadata.json"
    feature_meta_hash = _sha256(feature_meta_path)
    if baseline_result.get("feature_metadata_sha256") != feature_meta_hash:
        raise ValueError("baseline used a different frozen feature cache")
    if candidate_result.get("feature_metadata_sha256") != feature_meta_hash:
        raise ValueError("candidate used a different frozen feature cache")
    if candidate_result.get("target_policy") != "crowd_vote_soft":
        raise ValueError("candidate run is not the predeclared crowd_vote_soft policy")
    if "paired" not in baseline_result.get("modes", []):
        raise ValueError("baseline run does not contain a paired mode")
    if candidate_result.get("modes") != ["paired"]:
        raise ValueError("candidate run must be paired-only")

    with np.load(feature_dir / "validation-rows.npz", allow_pickle=False) as data:
        targets = data["target"].astype(np.int64, copy=True)
        votes = data["crowd_unanswerable_votes"].astype(np.int64, copy=True)
        groups = data["question_group_sha256"].copy()
    prediction_files = {
        "baseline": baseline_dir / "paired-validation-predictions.jsonl",
        "candidate": candidate_dir / "paired-validation-predictions.jsonl",
    }
    loaded = {key: _read_predictions(path) for key, path in prediction_files.items()}
    for name, rows in loaded.items():
        if len(rows) != len(targets):
            raise ValueError(f"{name} prediction count does not match validation features")
        for index, row in enumerate(rows):
            expected_label = "answerable" if targets[index] else "unanswerable"
            if (
                row.get("row_index") != index
                or row.get("question_group_sha256") != str(groups[index])
                or row.get("target") != expected_label
            ):
                raise ValueError(f"{name} validation row alignment mismatch at {index}")
    baseline = np.asarray([row["probabilities"] for row in loaded["baseline"]], dtype=np.float64)
    candidate = np.asarray([row["probabilities"] for row in loaded["candidate"]], dtype=np.float64)
    for name, probabilities in (("baseline", baseline), ("candidate", candidate)):
        if (
            probabilities.shape != (len(targets), 2)
            or not np.isfinite(probabilities).all()
            or np.any(probabilities < 0)
            or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)
        ):
            raise ValueError(f"invalid {name} probability matrix")

    return {
        "schema_version": 1,
        "status": "POSTHOC_FIXED_VALIDATION_COMPARISON_NOT_BLIND",
        "same_feature_cache_sha256": feature_meta_hash,
        "validation_rows": len(targets),
        "question_groups": int(len(np.unique(groups))),
        "baseline": {
            "result_sha256": _sha256(baseline_result_path),
            "predictions_sha256": _sha256(prediction_files["baseline"]),
            "selected_epoch": baseline_result["variants"]["paired"]["best_epoch"],
            "metrics": _metrics(baseline, targets, votes),
        },
        "candidate": {
            "result_sha256": _sha256(candidate_result_path),
            "predictions_sha256": _sha256(prediction_files["candidate"]),
            "selected_epoch": candidate_result["variants"]["paired"]["best_epoch"],
            "metrics": _metrics(candidate, targets, votes),
        },
        "paired_group_bootstrap": _grouped_delta(candidate, baseline, targets, votes, groups),
        "caveat": (
            "Internal validation was previously used for selection and exposed; "
            "crowd votes are noisy consensus, not independent expert labels."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare_runs(
        baseline_dir=args.baseline,
        candidate_dir=args.candidate,
        feature_dir=args.features,
        output_path=args.output,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
