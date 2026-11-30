"""Evaluate fixed epoch-24 Clotho TRAIN-fold checkpoints without fold selection.

This is a no-fit sensitivity audit of the previously saved, fixed-budget final
states. It loads only the original TRAIN partition and TRAIN-only features;
publisher validation/test, calibration, and sealed-audit inputs are not accepted.
The result is internal development evidence, not a fresh holdout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

ARMS = ("hard_majority", "soft_vote")
SEED = 17


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def load_saved_fold_ids(rows: list[dict[str, Any]], payload: list[dict[str, Any]]) -> list[int]:
    """Validate and align the frozen fold assignment to TRAIN row order."""
    by_id: dict[str, dict[str, Any]] = {}
    for entry in payload:
        example_id = str(entry["example_id"])
        if example_id in by_id:
            raise ValueError("saved fold assignment contains duplicate example IDs")
        by_id[example_id] = entry
    expected_ids = [str(row["example_id"]) for row in rows]
    if set(by_id) != set(expected_ids) or len(by_id) != len(expected_ids):
        raise ValueError("saved fold assignment does not exactly cover TRAIN rows")
    fold_ids = []
    group_folds: dict[str, int] = {}
    for row in rows:
        entry = by_id[str(row["example_id"])]
        group_id = str(row["group_id"])
        fold = int(entry["fold"])
        if str(entry["group_id"]) != group_id:
            raise ValueError("saved group identity differs from frozen TRAIN row")
        if not 0 <= fold < 5:
            raise ValueError("saved fold index is outside the five-fold protocol")
        previous = group_folds.setdefault(group_id, fold)
        if previous != fold:
            raise ValueError("one uploader group crosses saved folds")
        fold_ids.append(fold)
    if set(fold_ids) != set(range(5)):
        raise ValueError("saved fold assignment does not contain all five folds")
    return fold_ids


def validate_fixed_run(
    run_dir: Path,
) -> tuple[dict[str, Any], dict[tuple[int, str], dict[str, Any]]]:
    protocol = json.loads((run_dir / "protocol.json").read_text(encoding="utf-8"))
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    if protocol.get("epochs") != 24 or protocol.get("folds") != 5:
        raise ValueError("source run does not match fixed 24-epoch, five-fold protocol")
    if protocol.get("device") != "cpu" or protocol.get("seed") != SEED:
        raise ValueError("source run device or seed differs from pinned protocol")
    expected_hash = result.get("fold_assignment_sha256")
    assignment_path = run_dir / "fold-assignment.json"
    if sha256_bytes(assignment_path.read_bytes()) != expected_hash:
        raise ValueError("saved fold-assignment hash does not match source result")
    entries = {(int(row["fold"]), str(row["arm"])): row for row in result.get("folds", [])}
    expected_keys = {(fold, arm) for fold in range(5) for arm in ARMS}
    if set(entries) != expected_keys:
        raise ValueError("source result lacks exactly one final checkpoint per fold and arm")
    for (fold, arm), entry in entries.items():
        if entry.get("best_epoch") is None or entry.get("final_state_sha256") is None:
            raise ValueError(f"missing final checkpoint receipt for fold={fold}, arm={arm}")
    return protocol, entries


def _metrics(rows: list[dict[str, Any]], probabilities: np.ndarray) -> dict[str, Any]:
    from scripts.pretrained_reuse.fit_clotho_soft_vote_train_cv import binary_metrics

    target = np.asarray([int(row["target"]) for row in rows], dtype=np.int64)
    vote_fraction = np.asarray([float(row["yes_vote_fraction"]) for row in rows], dtype=np.float64)
    metrics = binary_metrics(target, probabilities)
    clipped = np.clip(probabilities, 1e-7, 1.0 - 1e-7)
    metrics["vote_fraction_nll"] = float(
        -(vote_fraction * np.log(clipped) + (1 - vote_fraction) * np.log(1 - clipped)).mean()
    )
    metrics["vote_fraction_brier"] = float((2 * (probabilities - vote_fraction) ** 2).mean())
    metrics["examples"] = len(rows)
    metrics["uploader_groups"] = len({str(row["group_id"]) for row in rows})
    metrics["agreement_strata"] = {}
    for unanimous in (True, False):
        indices = np.asarray([bool(row["unanimous"]) is unanimous for row in rows])
        metrics["agreement_strata"]["unanimous" if unanimous else "two_to_one"] = (
            binary_metrics(target[indices], probabilities[indices]) if indices.any() else None
        )
    return metrics


def evaluate_fixed_epoch(
    *,
    train_json: Path,
    text_feature_dir: Path,
    audio_feature_dir: Path,
    source_run_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing result directory: {output_dir}")
    import torch

    from scripts.pretrained_reuse.fit_clotho_soft_vote_train_cv import (
        BOOTSTRAP_REPLICATES,
        HIDDEN_SIZE,
        cluster_bootstrap_deltas,
        load_train_only,
        normalize_candidate_features,
    )
    from tiny_omni_decision.decision import FrozenFeatureCandidateScorer

    torch.set_num_threads(4)
    started = time.perf_counter()
    rows, features, provenance = load_train_only(train_json, text_feature_dir, audio_feature_dir)
    protocol, checkpoint_entries = validate_fixed_run(source_run_dir)
    saved_folds = json.loads((source_run_dir / "fold-assignment.json").read_text(encoding="utf-8"))
    fold_ids = load_saved_fold_ids(rows, saved_folds)

    predictions: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ARMS}
    fold_metrics: list[dict[str, Any]] = []
    checkpoint_hashes: dict[str, str] = {}
    for fold in range(5):
        train_indices = torch.tensor(
            [index for index, fold_id in enumerate(fold_ids) if fold_id != fold],
            dtype=torch.long,
        )
        heldout_indices = torch.tensor(
            [index for index, fold_id in enumerate(fold_ids) if fold_id == fold],
            dtype=torch.long,
        )
        if not len(train_indices) or not len(heldout_indices):
            raise ValueError(f"empty train or held-out split in fold {fold}")
        normalized = normalize_candidate_features(features, train_indices)
        fold_rows = [rows[index] for index in heldout_indices.tolist()]
        for arm in ARMS:
            receipt = checkpoint_entries[(fold, arm)]
            checkpoint_path = source_run_dir / f"fold-{fold}" / arm / "final.pt"
            checkpoint_bytes = checkpoint_path.read_bytes()
            checkpoint_hash = sha256_bytes(checkpoint_bytes)
            if checkpoint_hash != receipt["final_state_sha256"]:
                raise ValueError(f"final checkpoint hash mismatch: fold={fold}, arm={arm}")
            model = FrozenFeatureCandidateScorer(770, HIDDEN_SIZE)
            state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True)
            model.eval()
            with torch.inference_mode():
                logits = model(normalized[heldout_indices])
                probability = logits.softmax(-1)[:, 1].numpy().astype(np.float64)
            if not np.isfinite(probability).all():
                raise ValueError(f"non-finite prediction: fold={fold}, arm={arm}")
            arm_predictions = []
            for row, p in zip(fold_rows, probability, strict=True):
                arm_predictions.append(
                    {
                        "example_id": row["example_id"],
                        "group_id": row["group_id"],
                        "fold": fold,
                        "target": int(row["target"]),
                        "yes_vote_fraction": float(row["yes_vote_fraction"]),
                        "unanimous": bool(row["unanimous"]),
                        "probability_yes": float(p),
                        "prediction": int(p > 0.5),
                    }
                )
            predictions[arm].extend(arm_predictions)
            fold_metrics.append(
                {
                    "fold": fold,
                    "arm": arm,
                    "checkpoint_policy": (
                        "saved final.pt at fixed epoch-24 cap; no fold-metric selection"
                    ),
                    "checkpoint_sha256": checkpoint_hash,
                    "heldout_metrics": _metrics(arm_predictions, probability),
                    "training_rows": int(len(train_indices)),
                    "heldout_rows": int(len(heldout_indices)),
                }
            )
            checkpoint_hashes[f"fold-{fold}/{arm}/final.pt"] = checkpoint_hash

    sorted_predictions = {
        arm: sorted(values, key=lambda row: row["example_id"])
        for arm, values in predictions.items()
    }
    if any(len(sorted_predictions[arm]) != len(rows) for arm in ARMS):
        raise ValueError("fixed-final predictions do not cover every TRAIN row exactly once")
    if [row["example_id"] for row in sorted_predictions[ARMS[0]]] != [
        row["example_id"] for row in sorted_predictions[ARMS[1]]
    ]:
        raise ValueError("the two fixed-final arms are not aligned by example ID")
    all_metrics = {
        arm: _metrics(
            sorted_predictions[arm],
            np.asarray(
                [row["probability_yes"] for row in sorted_predictions[arm]], dtype=np.float64
            ),
        )
        for arm in ARMS
    }
    bootstrap = cluster_bootstrap_deltas(
        sorted_predictions["hard_majority"], sorted_predictions["soft_vote"]
    )

    output_dir.mkdir(parents=True, exist_ok=False)
    prediction_path = output_dir / "fixed-epoch-predictions.jsonl"
    with prediction_path.open("x", encoding="utf-8", newline="\n") as stream:
        for arm in ARMS:
            for row in sorted_predictions[arm]:
                stream.write(json.dumps({"arm": arm, **row}, sort_keys=True) + "\n")
    result = {
        "status": "COMPLETE_FIXED_CHECKPOINT_EVALUATION",
        "scope": "original Clotho-AQA TRAIN only; no fitting or checkpoint selection",
        "source_run_protocol_sha256": sha256_bytes((source_run_dir / "protocol.json").read_bytes()),
        "source_run_result_sha256": sha256_bytes((source_run_dir / "result.json").read_bytes()),
        "source_fold_assignment_sha256": sha256_bytes(
            (source_run_dir / "fold-assignment.json").read_bytes()
        ),
        "provenance": provenance,
        "checkpoint_policy": (
            "Use only each arm/fold final.pt saved at the prespecified 24-epoch cap. "
            "Do not select or calibrate using held-out-fold labels."
        ),
        "fixed_epoch_metrics": all_metrics,
        "paired_uploader_bootstrap_soft_minus_hard": bootstrap,
        "fold_metrics": fold_metrics,
        "checkpoint_sha256": checkpoint_hashes,
        "prediction_sha256": sha256_bytes(prediction_path.read_bytes()),
        "unique_train_examples": len(rows),
        "unique_train_uploader_groups": len({str(row["group_id"]) for row in rows}),
        "seed": SEED,
        "folds": 5,
        "fixed_epoch": 24,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": SEED,
        "device": "cpu",
        "gpu_used": False,
        "training_performed": False,
        "publisher_validation_or_test_used": False,
        "sealed_audit_used": False,
        "wall_seconds": time.perf_counter() - started,
        "limitation": (
            "The data are previously used TRAIN records and the features/checkpoints "
            "come from an exposed development workflow. Fixed-final scoring removes "
            "within-fold best-epoch selection for this sensitivity analysis only; "
            "it is not blind or fresh generalization evidence."
        ),
    }
    (output_dir / "result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-json", required=True, type=Path)
    parser.add_argument("--text-feature-dir", required=True, type=Path)
    parser.add_argument("--audio-feature-dir", required=True, type=Path)
    parser.add_argument("--source-run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate_fixed_epoch(**vars(args)), sort_keys=True))


if __name__ == "__main__":
    main()
