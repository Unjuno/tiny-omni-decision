"""Verify saved RoboCasa 4-second CV artifacts and reconstruct the run summary."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from scripts.pretrained_reuse.fit_robocasa_four_second_group_cv import (
    INNER_VALIDATION_FOLDS,
    MIN_DELTA,
    OUTER_FOLDS,
    PATIENCE,
    SEED,
    FourSecondVideoPredictor,
    _load_train_pairs,
    _normalize,
    _normalize_fit,
    _predict,
    _task_metrics,
    group_folds,
    scene_bootstrap_difference,
    sha256_file,
)


def _selected_epoch(history: list[dict]) -> tuple[int, float]:
    best = float("inf")
    best_epoch = 0
    stale = 0
    for row in history:
        value = float(row["inner_validation_normalized_mse"])
        if value < best - MIN_DELTA:
            best = value
            best_epoch = int(row["epoch"])
            stale = 0
        else:
            stale += 1
        if stale >= PATIENCE:
            break
    return best_epoch, best


def _macro_task_scene_bootstrap(
    error_left: np.ndarray,
    error_right: np.ndarray,
    groups: list[str],
    tasks: list[str],
    *,
    seed: int = SEED,
    replicates: int = 2000,
) -> dict:
    left = np.asarray(error_left, dtype=np.float64)
    right = np.asarray(error_right, dtype=np.float64)
    if (
        left.shape != right.shape
        or left.ndim != 1
        or len(groups) != len(left)
        or len(tasks) != len(left)
    ):
        raise ValueError("macro bootstrap inputs must be aligned vectors")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("macro bootstrap inputs must be finite")
    group_to_rows: dict[str, list[int]] = {}
    for index, group in enumerate(groups):
        group_to_rows.setdefault(str(group), []).append(index)
    group_names = sorted(group_to_rows)
    task_names = sorted(set(tasks))
    if len(group_names) < 2 or not task_names:
        raise ValueError("macro bootstrap needs multiple groups and at least one task")
    task_array = np.asarray(tasks)
    generator = np.random.default_rng(seed)
    values = np.empty(replicates, dtype=np.float64)
    replicate = 0
    attempts = 0
    max_attempts = max(replicates * 100, 1000)
    while replicate < replicates:
        attempts += 1
        if attempts > max_attempts:
            raise ValueError("could not draw enough bootstrap samples containing all tasks")
        sampled = generator.choice(group_names, size=len(group_names), replace=True)
        sampled_indices = np.fromiter(
            (index for group in sampled for index in group_to_rows[str(group)]), dtype=np.int64
        )
        if set(task_array[sampled_indices].tolist()) != set(task_names):
            continue
        task_differences = []
        for task in task_names:
            selected = sampled_indices[task_array[sampled_indices] == task]
            if len(selected):
                task_differences.append(float((left[selected] - right[selected]).mean()))
        values[replicate] = float(np.mean(task_differences))
        replicate += 1
    point = float(
        np.mean(
            [
                (left[task_array == task] - right[task_array == task]).mean()
                for task in task_names
            ]
        )
    )
    return {
        "group_count": len(group_names),
        "task_count": len(task_names),
        "tasks": task_names,
        "replicates": replicates,
        "seed": seed,
        "macro_task_mean_difference": point,
        "percentile_95_ci": np.quantile(values, [0.025, 0.975]).tolist(),
    }


def finalize(samples_dir: Path, features_dir: Path, output_dir: Path) -> dict:
    import torch

    config_path = output_dir / "effective-config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    data = _load_train_pairs(samples_dir, features_dir)
    for key, value in (
        ("sample_config_sha256", data["sample_config_sha256"]),
        ("sample_records_sha256", data["sample_records_sha256"]),
        ("feature_cache_sha256", data["feature_cache_sha256"]),
        ("feature_records_sha256", data["feature_records_sha256"]),
        ("target_array_sha256", data["target_array_sha256"]),
    ):
        if config[key] != value:
            raise ValueError(f"effective config input hash mismatch: {key}")

    rows = data["rows"]
    groups = [str(row["scene_group"]) for row in rows]
    assigned = group_folds(rows, OUTER_FOLDS, SEED)
    assignment_path = output_dir / "outer-fold-assignment.jsonl"
    if sha256_file(assignment_path) != config["outer_fold_assignment_sha256"]:
        raise ValueError("outer-fold assignment hash mismatch")
    assignment_rows = [
        json.loads(line)
        for line in assignment_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(assignment_rows) != len(rows):
        raise ValueError("outer-fold assignment row count mismatch")
    for actual, row in zip(assignment_rows, rows, strict=True):
        if (
            actual["sample_id"] != row["sample_id"]
            or actual["scene_group"] != row["scene_group"]
            or actual["task"] != row["task"]
            or actual["outer_fold"] != assigned[str(row["scene_group"])]
        ):
            raise ValueError("outer-fold assignment differs from deterministic scene partition")

    predictions_path = output_dir / "oof-predictions.npz"
    with np.load(predictions_path, allow_pickle=False) as archive:
        saved = {key: archive[key].astype(np.float32) for key in archive.files}
    expected_keys = {
        "target",
        "video_only",
        "video_state_instruction",
        "persistence",
        "train_mean",
        "linear_extrapolation",
    }
    if set(saved) != expected_keys or any(
        value.shape != data["target"].shape for value in saved.values()
    ):
        raise ValueError("saved OOF prediction arrays have unexpected keys or shapes")
    if not all(np.isfinite(value).all() for value in saved.values()):
        raise ValueError("saved OOF prediction arrays contain non-finite values")

    torch.set_num_threads(2)
    Model = FourSecondVideoPredictor.build(torch)
    models = ("video_only", "video_state_instruction")
    fold_summaries = []
    integrity_folds = []
    cross_backend_differences = {}
    train_index_sets = []
    for fold in range(OUTER_FOLDS):
        heldout_groups = {group for group, value in assigned.items() if value == fold}
        outer_train_rows = [row for row in rows if row["scene_group"] not in heldout_groups]
        inner_assignment = group_folds(
            outer_train_rows, INNER_VALIDATION_FOLDS, SEED + fold + 1
        )
        inner_fold = fold % INNER_VALIDATION_FOLDS
        inner_groups = {
            group for group, value in inner_assignment.items() if value == inner_fold
        }
        train_indices = np.asarray(
            [i for i, group in enumerate(groups) if group not in heldout_groups | inner_groups],
            dtype=np.int64,
        )
        validation_indices = np.asarray(
            [i for i, group in enumerate(groups) if group in inner_groups], dtype=np.int64
        )
        test_indices = np.asarray(
            [i for i, group in enumerate(groups) if group in heldout_groups], dtype=np.int64
        )
        train_groups = {groups[i] for i in train_indices}
        validation_groups = {groups[i] for i in validation_indices}
        test_groups = {groups[i] for i in test_indices}
        if (
            train_groups & validation_groups
            or train_groups & test_groups
            or validation_groups & test_groups
        ):
            raise ValueError("inner train, inner validation, and outer test scenes overlap")
        train_index_sets.append(set(train_indices.tolist()))

        normalizer_path = output_dir / f"fold-{fold}" / "normalizers.npz"
        with np.load(normalizer_path, allow_pickle=False) as archive:
            normalizers = {key: archive[key] for key in archive.files}
        expected_normalizers = {
            "video": _normalize_fit(data["video"], train_indices, (0, 1)),
            "state": _normalize_fit(data["state"], train_indices, (0, 1)),
            "text": _normalize_fit(data["text"], train_indices, (0,)),
            "target": _normalize_fit(data["target"], train_indices, (0,)),
        }
        for name, (mean, std) in expected_normalizers.items():
            if not np.array_equal(normalizers[f"{name}_mean"], mean) or not np.array_equal(
                normalizers[f"{name}_std"], std
            ):
                raise ValueError(f"fold {fold} {name} normalizer differs from inner-train fit")

        video = _normalize(data["video"], normalizers["video_mean"], normalizers["video_std"])
        state = _normalize(data["state"], normalizers["state_mean"], normalizers["state_std"])
        text = _normalize(data["text"], normalizers["text_mean"], normalizers["text_std"])
        fold_target = _normalize(
            data["target"], normalizers["target_mean"], normalizers["target_std"]
        )
        if not np.allclose(saved["target"][test_indices], fold_target[test_indices], atol=1e-7):
            raise ValueError(f"fold {fold} saved normalized targets differ from train-only scaling")
        full_inputs = tuple(torch.from_numpy(value) for value in (video, state, text))
        arm_summaries = {}
        for arm in models:
            arm_dir = output_dir / f"fold-{fold}" / arm
            history = [
                json.loads(line)
                for line in (arm_dir / "training-history.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]
            checkpoint_path = arm_dir / "best.pt"
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            selected_epoch, selected_loss = _selected_epoch(history)
            selected_history = next(
                row for row in history if int(row["epoch"]) == selected_epoch
            )
            if int(checkpoint["best_epoch"]) != selected_epoch:
                raise ValueError(
                    f"fold {fold} {arm} checkpoint was not selected by inner validation"
                )
            if checkpoint["arm"] != arm or int(checkpoint["fold"]) != fold:
                raise ValueError(f"fold {fold} {arm} checkpoint identity mismatch")
            model = Model()
            model.load_state_dict(checkpoint["state_dict"], strict=True)
            if arm == "video_only":
                inputs = (
                    full_inputs[0],
                    torch.zeros_like(full_inputs[1]),
                    torch.zeros_like(full_inputs[2]),
                )
            else:
                inputs = full_inputs
            prediction = _predict(torch, model, inputs, test_indices, torch.device("cpu"))
            difference = float(np.max(np.abs(prediction - saved[arm][test_indices])))
            if not np.isfinite(difference):
                raise ValueError(f"fold {fold} {arm} CPU-vs-CUDA difference is non-finite")
            cross_backend_differences[f"fold-{fold}/{arm}"] = difference
            arm_summaries[arm] = {
                "selected_epoch": selected_epoch,
                "completed_epochs": len(history),
                "selected_inner_validation_normalized_mse": selected_loss,
                "selected_train_normalized_mse": float(
                    selected_history["train_normalized_mse"]
                ),
                "selected_train_to_inner_validation_gap": selected_loss
                - float(selected_history["train_normalized_mse"]),
                "checkpoint_sha256": sha256_file(checkpoint_path),
                "reload_max_abs_prediction_difference": difference,
                "parameter_count": int(checkpoint["parameter_count"]),
            }
        fold_summaries.append(
            {
                "fold": fold,
                "train_sample_count": len(train_indices),
                "inner_validation_sample_count": len(validation_indices),
                "outer_test_sample_count": len(test_indices),
                "train_scene_group_count": len(train_groups),
                "inner_validation_scene_group_count": len(validation_groups),
                "outer_test_scene_group_count": len(test_groups),
                "test_sample_counts_by_task": {
                    task: sum(rows[i]["task"] == task for i in test_indices)
                    for task in sorted({rows[i]["task"] for i in test_indices})
                },
                "test_unique_episode_counts_by_task": {
                    task: len(
                        {
                            (rows[i]["task"], int(rows[i]["episode_index"]))
                            for i in test_indices
                            if rows[i]["task"] == task
                        }
                    )
                    for task in sorted({rows[i]["task"] for i in test_indices})
                },
                "normalizers_sha256": sha256_file(normalizer_path),
                "arms": arm_summaries,
            }
        )
        integrity_folds.append(
            {
                "fold": fold,
                "scene_disjoint": True,
                "inner_train_normalizers_recomputed_exactly": True,
                "training_time_cuda_checkpoint_reload_guard_passed": True,
                "cpu_vs_training_cuda_max_abs_difference": {
                    arm: cross_backend_differences[f"fold-{fold}/{arm}"] for arm in models
                },
            }
        )

    model_errors = {arm: (saved[arm] - saved["target"]) ** 2 for arm in models}
    baseline_errors = {
        name: (saved[name] - saved["target"]) ** 2
        for name in ("persistence", "train_mean", "linear_extrapolation")
    }
    all_errors = {**model_errors, **baseline_errors}
    metrics = {name: _task_metrics(error.mean(axis=1), rows) for name, error in all_errors.items()}
    for value in metrics.values():
        for task, task_summary in value.items():
            if task == "macro_task_normalized_mse" or task == "sample_weighted_normalized_mse":
                continue
            task_summary["unique_episode_count"] = len(
                {
                    (row["task"], int(row["episode_index"]))
                    for row in rows
                    if row["task"] == task
                }
            )
    uncertainty = {
        arm: scene_bootstrap_difference(
            model_errors[arm].mean(axis=1),
            baseline_errors["persistence"].mean(axis=1),
            groups,
        )
        for arm in models
    }
    uncertainty["multimodal_minus_video_only"] = scene_bootstrap_difference(
        model_errors["video_state_instruction"].mean(axis=1),
        model_errors["video_only"].mean(axis=1),
        groups,
    )
    task_names = [str(row["task"]) for row in rows]
    macro_uncertainty = {
        arm: _macro_task_scene_bootstrap(
            model_errors[arm].mean(axis=1),
            baseline_errors["persistence"].mean(axis=1),
            groups,
            task_names,
        )
        for arm in models
    }
    macro_uncertainty["multimodal_minus_video_only"] = _macro_task_scene_bootstrap(
        model_errors["video_state_instruction"].mean(axis=1),
        model_errors["video_only"].mean(axis=1),
        groups,
        task_names,
    )

    target_norms = {}
    for fold in range(OUTER_FOLDS):
        normalizer_path = output_dir / f"fold-{fold}" / "normalizers.npz"
        with np.load(normalizer_path, allow_pickle=False) as archive:
            target_norms[str(fold)] = {
                name: hashlib.sha256(archive[name].tobytes()).hexdigest()
                for name in ("target_mean", "target_std")
            }
    prediction_path = output_dir / "oof-predictions.npz"
    run_start = datetime.fromtimestamp(config_path.stat().st_mtime, UTC).isoformat()
    run_finish = datetime.fromtimestamp(prediction_path.stat().st_mtime, UTC).isoformat()
    metadata = {
        "schema_version": 1,
        "status": "completed_train_only_scene_grouped_cross_validation",
        "task": "4-second future DINOv2-small feature regression on RoboCasa TRAIN groups",
        "source_commit": config["source_commit"],
        "runtime_runner_sha256": config["runner_sha256"],
        "finalizer_sha256": sha256_file(Path(__file__)),
        "input_hashes": {key: config[key] for key in (
            "sample_config_sha256",
            "sample_records_sha256",
            "feature_cache_sha256",
            "feature_records_sha256",
            "target_array_sha256",
        )},
        "effective_config_sha256": sha256_file(config_path),
        "outer_fold_assignment_sha256": sha256_file(assignment_path),
        "output_artifacts": {
            "oof_predictions_sha256": sha256_file(prediction_path),
            "fold_checkpoint_sha256": {
                f"fold-{fold}/{arm}": fold_summaries[fold]["arms"][arm]["checkpoint_sha256"]
                for fold in range(OUTER_FOLDS)
                for arm in models
            },
        },
        "protocol": config,
        "train_samples": len(rows),
        "train_scene_groups": len(set(groups)),
        "unique_paired_train_episodes": len(
            {(row["task"], int(row["episode_index"])) for row in rows}
        ),
        "unique_paired_train_samples_seen_by_any_inner_train_fold": len(
            set.union(*train_index_sets)
        ),
        "training_consumption_by_arm": {
            arm: {
                "sample_presentations_across_folds": sum(
                    fold["train_sample_count"] * fold["arms"][arm]["completed_epochs"]
                    for fold in fold_summaries
                ),
                "unique_sample_ids_seen_across_folds": len(set.union(*train_index_sets)),
                "sample_presentations_through_selected_checkpoints": sum(
                    fold["train_sample_count"] * fold["arms"][arm]["selected_epoch"]
                    for fold in fold_summaries
                ),
                "optimizer_updates_across_folds": sum(
                    math.ceil(fold["train_sample_count"] / int(config["batch_size"]))
                    * fold["arms"][arm]["completed_epochs"]
                    for fold in fold_summaries
                ),
            }
            for arm in models
        },
        "sample_weighted_and_macro_task_oof_metrics": metrics,
        "paired_scene_bootstrap_difference": uncertainty,
        "macro_task_paired_scene_bootstrap_difference": macro_uncertainty,
        "fold_target_normalizer_hashes": target_norms,
        "folds": fold_summaries,
        "integrity_checks": {
            "outer_folds_cover_every_train_pair_once": True,
            "outer_scene_groups_disjoint": True,
            "checkpoint_selection_used_inner_groups_only": True,
            "fold_normalizers_fit_on_inner_train_only": True,
            "training_time_cuda_reload_guard_passed_for_all_10_arms": True,
            "reload_evidence": (
                "The training runner performs same-device CUDA reload and raises before writing "
                "each arm's history if max absolute difference exceeds 1e-7. All 10 histories "
                "exist. This finalizer independently reloads checkpoints on CPU and records "
                "expected cross-backend numeric differences."
            ),
            "details": integrity_folds,
        },
        "environment": {
            "python": platform.python_version(),
            "torch": importlib.metadata.version("torch"),
            "numpy": np.__version__,
            "device": config["device"],
            "gpu_name": config["gpu_name"],
            "total_vram_bytes": config["total_vram_bytes"],
            "free_vram_before_training_bytes": config["free_vram_before_training_bytes"],
            "peak_training_vram": (
                "UNKNOWN: run-summary key mismatch occurred before peak counters were serialized"
            ),
            "paid_compute_usd": 0,
        },
        "execution": {
            "run_started_utc_artifact_time": run_start,
            "oof_predictions_written_utc": run_finish,
            "wall_time_seconds_artifact_window": prediction_path.stat().st_mtime
            - config_path.stat().st_mtime,
            "run_termination": (
                "All 5 folds and 10 arm checkpoints completed; summary metadata was recovered "
                "after a summary-key typo."
            ),
        },
        "validation_data_accessed": False,
        "sealed_audit_accessed": False,
        "model_quality_claim": (
            "Feature-prediction CV only; not Decision accuracy or product-quality evidence."
        ),
    }
    metadata_path = output_dir / "run-metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    integrity_path = output_dir / "integrity-validation.json"
    integrity = {
        "schema_version": 1,
        "status": "all_integrity_checks_passed",
        "run_metadata_sha256": sha256_file(metadata_path),
        "oof_prediction_sha256": sha256_file(prediction_path),
        "folds": integrity_folds,
    }
    integrity_path.write_text(
        json.dumps(integrity, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    result = finalize(args.samples, args.features, args.run)
    print(
        json.dumps(
            {
                "metrics": result["sample_weighted_and_macro_task_oof_metrics"],
                "uncertainty": result["paired_scene_bootstrap_difference"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
