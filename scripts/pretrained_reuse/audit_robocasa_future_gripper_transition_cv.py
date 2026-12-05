"""Cross-validate one train-only RoboCasa future-gripper transition diagnostic."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

SEED = 17
FOLDS = 5
WEIGHT_DECAY = 1e-3
ROUTES = (
    "task_only",
    "task_text",
    "task_state",
    "task_temporal_video",
    "task_state_text_temporal_video",
)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def stable_group_folds(groups: list[str], *, n_splits: int = FOLDS, seed: int = SEED) -> np.ndarray:
    """Assign groups without labels, using a reproducible hash and no row leakage."""
    if n_splits < 2 or not groups or any(not group for group in groups):
        raise ValueError("fold assignment requires groups and at least two folds")
    unique_groups = sorted(set(groups))
    if len(unique_groups) < n_splits:
        raise ValueError("fewer independent groups than folds")
    assignments = {
        group: int.from_bytes(hashlib.sha256(f"{seed}:{group}".encode()).digest()[:8], "big")
        % n_splits
        for group in unique_groups
    }
    if set(assignments.values()) != set(range(n_splits)):
        raise ValueError("hash fold assignment left one or more folds empty")
    return np.asarray([assignments[group] for group in groups], dtype=np.int64)


def binary_metrics(target: np.ndarray, probabilities: np.ndarray) -> dict[str, float | int]:
    y = np.asarray(target, dtype=np.int64)
    p = np.asarray(probabilities, dtype=np.float64)
    if y.ndim != 1 or p.shape != (len(y), 2) or not len(y):
        raise ValueError("metrics require aligned nonempty binary targets and probabilities")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all():
        raise ValueError("metrics require finite binary targets and probabilities")
    if np.any(p < 0) or np.any(p > 1) or not np.allclose(p.sum(axis=1), 1, atol=1e-6):
        raise ValueError("probability rows must sum to one")
    predicted = p.argmax(axis=1)
    correct = predicted == y
    recalls = [float((predicted[y == label] == label).mean()) for label in (0, 1)]
    confidence = p.max(axis=1)
    ece = 0.0
    for index in range(15):
        lower = index / 15
        upper = (index + 1) / 15
        mask = (confidence >= lower) & (confidence < upper)
        if index == 14:
            mask |= confidence == 1.0
        if mask.any():
            ece += float(mask.mean()) * abs(float(correct[mask].mean() - confidence[mask].mean()))
    one_hot = np.eye(2, dtype=np.float64)[y]
    return {
        "count": len(y),
        "transition_prevalence": float(y.mean()),
        "accuracy": float(correct.mean()),
        "balanced_accuracy": float(np.mean(recalls)),
        "transition_recall": recalls[1],
        "nll": float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()),
        "brier": float(np.square(p - one_hot).sum(axis=1).mean()),
        "ece_15": float(ece),
        "mean_confidence": float(confidence.mean()),
    }


def fit_cpu_logistic(
    train_x: np.ndarray, train_y: np.ndarray, evaluate_x: np.ndarray
) -> tuple[np.ndarray, dict[str, float]]:
    """Fit once and return held-out probabilities; never initializes CUDA."""
    import torch
    from torch import nn

    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    model = nn.Linear(train_x.shape[1], 2, device="cpu")
    optimizer = torch.optim.LBFGS(
        model.parameters(),
        lr=0.8,
        max_iter=120,
        tolerance_grad=1e-7,
        tolerance_change=1e-10,
        line_search_fn="strong_wolfe",
    )
    features = torch.from_numpy(np.ascontiguousarray(train_x, dtype=np.float32))
    labels = torch.from_numpy(np.asarray(train_y, dtype=np.int64))
    calls = 0

    def closure():
        nonlocal calls
        calls += 1
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(features), labels)
        loss = loss + 0.5 * WEIGHT_DECAY * model.weight.square().sum()
        loss.backward()
        return loss

    started = time.perf_counter()
    optimizer.step(closure)
    elapsed = time.perf_counter() - started
    with torch.no_grad():
        logits = (
            model(torch.from_numpy(np.ascontiguousarray(evaluate_x, dtype=np.float32)))
            .cpu()
            .numpy()
        )
    logits -= logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    return exp_logits / exp_logits.sum(axis=1, keepdims=True), {
        "elapsed_seconds": elapsed,
        "optimizer_closure_calls": calls,
    }


def run_audit(samples_dir: Path, feature_dir: Path, output_dir: Path) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(output_dir)
    sample_records_path = samples_dir / "records.jsonl"
    feature_records_path = feature_dir / "records.jsonl"
    sample_records = sample_records_path.read_bytes()
    feature_records = feature_records_path.read_bytes()
    if sample_records != feature_records:
        raise ValueError("sample and feature record files differ")
    records = [json.loads(line) for line in sample_records.decode("utf-8").splitlines()]
    train_indices = np.asarray(
        [index for index, row in enumerate(records) if row.get("split") == "train"],
        dtype=np.int64,
    )
    if not len(train_indices) or any(
        row.get("split") not in {"train", "validation"} for row in records
    ):
        raise ValueError("unexpected or empty sample split")
    train_records = [records[index] for index in train_indices]
    groups = [str(row["scene_group"]) for row in train_records]
    folds = stable_group_folds(groups)

    with np.load(samples_dir / "targets-and-inputs.npz", allow_pickle=False) as samples:
        if "future_action_targets" not in samples.files or "action_targets" not in samples.files:
            raise ValueError("future and current action targets are required")
        current = np.asarray(samples["action_targets"], dtype=np.float32)
        future = np.asarray(samples["future_action_targets"], dtype=np.float32)
        state = np.asarray(samples["state_sequences"], dtype=np.float32)[train_indices]
    if (
        current.shape != (len(records), 12)
        or future.shape != current.shape
        or state.shape != (len(train_indices), 4, 16)
        or not np.isfinite(state).all()
    ):
        raise ValueError("input/target arrays do not align with records")
    current_command = current[train_indices, 11]
    future_command = future[train_indices, 11]
    if np.any(np.abs(current_command) < 1e-7) or np.any(np.abs(future_command) < 1e-7):
        raise ValueError("zero gripper command cannot be classified as open or close")
    target = ((current_command > 0) != (future_command > 0)).astype(np.int64)

    from scripts.pretrained_reuse.fit_robocasa_pickplace_gripper_decision import (
        _design_matrices,
        _normalize,
    )

    with np.load(feature_dir / "frozen-features.npz", allow_pickle=False) as frozen:
        train_frozen = {
            "unique_video_features": frozen["unique_video_features"],
            "sample_video_feature_ids": np.asarray(frozen["sample_video_feature_ids"])[
                train_indices
            ],
            "text_features": frozen["text_features"],
            "sample_text_feature_ids": np.asarray(frozen["sample_text_feature_ids"])[train_indices],
        }
        train_matrices = _design_matrices(train_records, {"state_sequences": state}, train_frozen)
    matrices = {route: np.asarray(train_matrices[route], dtype=np.float32) for route in ROUTES}
    oof = {route: np.full((len(train_indices), 2), np.nan, dtype=np.float64) for route in ROUTES}
    prior_oof = np.full((len(train_indices), 2), np.nan, dtype=np.float64)
    fold_results: dict[str, list[dict[str, Any]]] = {route: [] for route in ROUTES}
    timing: dict[str, float] = defaultdict(float)
    fold_receipts = []

    for fold in range(FOLDS):
        held = folds == fold
        fit = ~held
        if not held.any() or len(np.unique(target[fit])) < 2 or len(np.unique(target[held])) < 2:
            raise ValueError(f"fold {fold} lacks rows or both transition classes")
        prevalence = float(target[fit].mean())
        prior_oof[held] = np.column_stack(
            (np.full(held.sum(), 1 - prevalence), np.full(held.sum(), prevalence))
        )
        fold_receipts.append(
            {
                "fold": fold,
                "train_rows": int(fit.sum()),
                "heldout_rows": int(held.sum()),
                "train_groups": len(set(np.asarray(groups)[fit].tolist())),
                "heldout_groups": len(set(np.asarray(groups)[held].tolist())),
                "train_transition_prevalence": prevalence,
                "heldout_transition_prevalence": float(target[held].mean()),
            }
        )
        for route in ROUTES:
            train_x, held_x, _, _ = _normalize(matrices[route][fit], matrices[route][held])
            probabilities, stats = fit_cpu_logistic(train_x, target[fit], held_x)
            timing[route] += stats["elapsed_seconds"]
            oof[route][held] = probabilities
            fold_results[route].append(
                {
                    "fold": fold,
                    "heldout": binary_metrics(target[held], oof[route][held]),
                    "optimizer_closure_calls": stats["optimizer_closure_calls"],
                    "fit_seconds": stats["elapsed_seconds"],
                }
            )

    if not all(np.isfinite(value).all() for value in [*oof.values(), prior_oof]):
        raise RuntimeError("cross-validation left predictions unfilled")
    group_rows: dict[str, list[int]] = defaultdict(list)
    for index, group in enumerate(groups):
        group_rows[group].append(index)
    summary: dict[str, Any] = {
        "status": "TRAIN_ONLY_DIAGNOSTIC_NOT_MODEL_SELECTION",
        "task": "predict whether gripper command at query+20 frames differs from command at query",
        "seed": SEED,
        "folds": FOLDS,
        "grouping": "layout_style_scene_group; deterministic SHA-256 folds; groups stay intact",
        "target_definition": "1 when current and +20-frame gripper-action signs differ",
        "input_routes": list(ROUTES),
        "optimizer": {
            "type": "CPU torch.nn.Linear + LBFGS",
            "weight_decay": WEIGHT_DECAY,
            "max_iter": 120,
        },
        "counts": {
            "train_rows": len(train_indices),
            "train_scene_groups": len(group_rows),
            "positive_transitions": int(target.sum()),
            "negative_continuations": int((target == 0).sum()),
            "episodes": len({(row["task"], row["episode_index"]) for row in train_records}),
        },
        "folds_detail": fold_receipts,
        "persistence_prior_baseline": binary_metrics(target, prior_oof),
        "out_of_fold_metrics": {
            route: {
                "pooled_oof": binary_metrics(target, oof[route]),
                "folds": fold_results[route],
                "fit_seconds": timing[route],
            }
            for route in ROUTES
        },
        "data_hashes": {
            "sample_records_sha256": sha256_bytes(sample_records),
            "feature_records_sha256": sha256_bytes(feature_records),
            "targets_sha256": hashlib.sha256(
                (samples_dir / "targets-and-inputs.npz").read_bytes()
            ).hexdigest(),
            "features_sha256": hashlib.sha256(
                (feature_dir / "frozen-features.npz").read_bytes()
            ).hexdigest(),
        },
        "runtime": {
            "python": platform.python_version(),
            "device": "CPU only; no CUDA tensors created",
        },
        "limits": [
            "Uses source-train rows only; this is not an untouched evaluation.",
            "The same four-task source was exposed during prior development.",
            "Diagnostic only; it does not select a product model or close Omni quality gates.",
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (output_dir / "oof-predictions.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for index, row in enumerate(train_records):
            record = {
                "sample_id": row["sample_id"],
                "scene_group": row["scene_group"],
                "fold": int(folds[index]),
                "target_transition": int(target[index]),
                "persistence_prior": prior_oof[index].tolist(),
                "probabilities": {route: oof[route][index].tolist() for route in ROUTES},
            }
            stream.write(json.dumps(record, sort_keys=True) + "\n")
    summary["prediction_file_sha256"] = hashlib.sha256(
        (output_dir / "oof-predictions.jsonl").read_bytes()
    ).hexdigest()
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run_audit(args.samples, args.features, args.output), indent=2))


if __name__ == "__main__":
    main()
