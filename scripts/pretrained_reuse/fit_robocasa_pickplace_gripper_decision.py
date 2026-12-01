"""Fit fixed frozen-feature gripper-choice readouts on grouped RoboCasa data."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

SEED = 17
WEIGHT_DECAY = 1e-3
BOOTSTRAP_REPLICATES = 2000
TASKS = (
    "PickPlaceCounterToStove",
    "PickPlaceDrawerToCounter",
    "PickPlaceSinkToCounter",
    "PickPlaceToasterToCounter",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _metrics(target: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    y = np.asarray(target, dtype=np.int64)
    p = np.asarray(probabilities, dtype=np.float64)
    if y.ndim != 1 or p.shape != (len(y), 2) or not len(y):
        raise ValueError("metrics require nonempty binary targets and two-class probabilities")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all():
        raise ValueError("metrics require binary targets and finite probabilities")
    if np.any(p < 0) or np.any(p > 1) or not np.allclose(p.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("probabilities must be normalized two-class rows")
    chosen = p[np.arange(len(y)), y]
    confidence = p.max(axis=1)
    correct = p.argmax(axis=1) == y
    ece = 0.0
    for lower in np.linspace(0.0, 1.0, 16)[:-1]:
        upper = lower + 1.0 / 15
        in_bin = (confidence >= lower) & (confidence < upper)
        if upper >= 1.0:
            in_bin |= confidence == 1.0
        if in_bin.any():
            ece += float(in_bin.mean()) * abs(
                float(correct[in_bin].mean() - confidence[in_bin].mean())
            )
    one_hot = np.eye(2, dtype=np.float64)[y]
    return {
        "count": int(len(y)),
        "accuracy": float(correct.mean()),
        "nll": float(-np.log(np.clip(chosen, 1e-12, 1.0)).mean()),
        "brier": float(np.square(p - one_hot).sum(axis=1).mean()),
        "ece_15": float(ece),
        "mean_confidence": float(confidence.mean()),
    }


def _binary_gripper_targets(actions: np.ndarray, expected_rows: int) -> np.ndarray:
    values = np.asarray(actions, dtype=np.float32)
    if values.shape != (expected_rows, 12) or not np.isfinite(values).all():
        raise ValueError("action targets do not match sample records")
    gripper = values[:, 11]
    if np.any(np.abs(gripper) < 1e-7):
        raise ValueError("gripper decision label contains an undefined zero action")
    return (gripper > 0).astype(np.int64)  # 0=open command, 1=close command.


def _design_matrices(
    records: list[dict[str, Any]], sample_inputs: Any, frozen: Any
) -> dict[str, np.ndarray]:
    n = len(records)
    tasks = [str(row["task"]) for row in records]
    if set(tasks) - set(TASKS):
        raise ValueError("unexpected task in sample records")
    task_one_hot = np.asarray(
        [[task == name for name in TASKS] for task in tasks], dtype=np.float32
    )
    state = np.asarray(sample_inputs["state_sequences"], dtype=np.float32)
    if state.shape != (n, 4, 16):
        raise ValueError("expected four 16-dimensional state observations per sample")
    state_last = state[:, -1]
    state_without_gripper = state[:, -1, :14]
    gripper_position = state[:, -1, 14:16]

    video_bank = np.asarray(frozen["unique_video_features"], dtype=np.float32)
    video_ids = np.asarray(frozen["sample_video_feature_ids"], dtype=np.int64)
    text_bank = np.asarray(frozen["text_features"], dtype=np.float32)
    text_ids = np.asarray(frozen["sample_text_feature_ids"], dtype=np.int64)
    if (
        video_ids.shape != (n, 4)
        or video_ids.min(initial=0) < 0
        or video_ids.max(initial=-1) >= len(video_bank)
    ):
        raise ValueError("sample video feature references are invalid")
    if (
        text_ids.shape != (n,)
        or text_ids.min(initial=0) < 0
        or text_ids.max(initial=-1) >= len(text_bank)
    ):
        raise ValueError("sample text feature references are invalid")
    video = video_bank[video_ids]
    text = text_bank[text_ids]
    if video.shape != (n, 4, 768) or text.shape != (n, 384):
        raise ValueError("unexpected frozen feature shape")
    if not all(np.isfinite(value).all() for value in (state_last, video, text)):
        raise ValueError("non-finite input feature")

    def join(*blocks: np.ndarray) -> np.ndarray:
        return np.concatenate((task_one_hot, *blocks), axis=1).astype(np.float32)

    return {
        "task_only": task_one_hot,
        "task_text": join(text),
        "task_gripper_position": join(gripper_position),
        "task_state_without_gripper": join(state_without_gripper),
        "task_state": join(state_last),
        "task_single_frame": join(video[:, -1]),
        "task_temporal_video": join(video.reshape(n, -1)),
        "task_state_temporal_video": join(state_last, video.reshape(n, -1)),
        "task_state_without_gripper_temporal_video": join(
            state_without_gripper, video.reshape(n, -1)
        ),
        "task_state_without_gripper_text_temporal_video": join(
            state_without_gripper, text, video.reshape(n, -1)
        ),
        "task_state_text_temporal_video": join(state_last, text, video.reshape(n, -1)),
    }


def _fit_logistic(
    train_x: np.ndarray, train_y: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    import torch
    from torch import nn

    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    device = torch.device("cpu")
    model = nn.Linear(train_x.shape[1], 2, device=device)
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
    closure_calls = 0

    def closure():
        nonlocal closure_calls
        closure_calls += 1
        optimizer.zero_grad(set_to_none=True)
        logits = model(features)
        loss = nn.functional.cross_entropy(logits, labels)
        loss = loss + 0.5 * WEIGHT_DECAY * model.weight.square().sum()
        loss.backward()
        return loss

    start = time.perf_counter()
    optimizer.step(closure)
    elapsed = time.perf_counter() - start
    with torch.no_grad():
        logits = model(features)
        train_loss = float(nn.functional.cross_entropy(logits, labels))
        grad = torch.cat([parameter.grad.detach().reshape(-1) for parameter in model.parameters()])
    return (
        model.weight.detach().cpu().numpy().copy(),
        model.bias.detach().cpu().numpy().copy(),
        {
            "train_cross_entropy": train_loss,
            "optimizer_closure_calls": closure_calls,
            "elapsed_seconds": elapsed,
            "final_gradient_norm": float(torch.linalg.vector_norm(grad)),
        },
    )


def _normalize(
    train: np.ndarray, evaluate: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = train.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = train.std(axis=0, dtype=np.float64).astype(np.float32)
    std[std < 1e-5] = 1.0
    return (train - mean) / std, (evaluate - mean) / std, mean, std


def _paired_group_bootstrap(
    target: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    groups: list[str],
    *,
    replicates: int = BOOTSTRAP_REPLICATES,
) -> dict[str, Any]:
    y = np.asarray(target, dtype=np.int64)
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    group_rows: dict[str, list[int]] = defaultdict(list)
    for index, group in enumerate(groups):
        group_rows[group].append(index)
    keys = sorted(group_rows)
    if (
        len(keys) < 2
        or len(y) != len(groups)
        or left.shape != (len(y), 2)
        or right.shape != (len(y), 2)
    ):
        raise ValueError("bootstrap arrays must align to at least two groups")
    generator = np.random.default_rng(SEED)
    accuracy_diff = []
    nll_diff = []
    for _ in range(replicates):
        sampled = generator.choice(keys, size=len(keys), replace=True)
        indices = np.fromiter((i for key in sampled for i in group_rows[str(key)]), dtype=np.int64)
        correct_left = left[indices].argmax(axis=1) == y[indices]
        correct_right = right[indices].argmax(axis=1) == y[indices]
        accuracy_diff.append(float(correct_left.mean() - correct_right.mean()))
        nll_left = -np.log(np.clip(left[indices, y[indices]], 1e-12, 1.0)).mean()
        nll_right = -np.log(np.clip(right[indices, y[indices]], 1e-12, 1.0)).mean()
        nll_diff.append(float(nll_left - nll_right))
    return {
        "unit": "layout_style_scene_group",
        "groups": len(keys),
        "replicates": replicates,
        "seed": SEED,
        "difference_direction": "left model minus right model",
        "accuracy_difference_ci95": np.quantile(accuracy_diff, [0.025, 0.975]).tolist(),
        "nll_difference_ci95": np.quantile(nll_diff, [0.025, 0.975]).tolist(),
    }


def fit_run(
    samples_dir: Path,
    feature_dir: Path,
    output_dir: Path,
    *,
    target_field: str = "action_targets",
) -> dict[str, Any]:
    import torch

    if output_dir.exists():
        raise FileExistsError(output_dir)
    sample_records_path = samples_dir / "records.jsonl"
    feature_records_path = feature_dir / "records.jsonl"
    sample_records_bytes = sample_records_path.read_bytes()
    feature_records_bytes = feature_records_path.read_bytes()
    if sample_records_bytes != feature_records_bytes:
        raise ValueError("feature and sample record order/content differ")
    records = [json.loads(line) for line in sample_records_bytes.decode("utf-8").splitlines()]
    sample_config = json.loads((samples_dir / "config.json").read_text(encoding="utf-8"))
    feature_result = json.loads((feature_dir / "result.json").read_text(encoding="utf-8"))
    if feature_result.get("source_records_sha256") != sha256_file(sample_records_path):
        raise ValueError("feature cache was produced from different sample records")
    if feature_result.get("trainable_encoder_parameters") != 0 or not feature_result.get(
        "loaded_strictly"
    ):
        raise ValueError("frozen encoders were not strictly loaded and frozen")
    inputs = np.load(samples_dir / "targets-and-inputs.npz", allow_pickle=False)
    frozen = np.load(feature_dir / "frozen-features.npz", allow_pickle=False)
    if target_field not in {"action_targets", "future_action_targets"}:
        raise ValueError("target_field must be action_targets or future_action_targets")
    if target_field not in inputs.files:
        raise ValueError(f"sample corpus does not contain target field {target_field}")
    actions = np.asarray(inputs[target_field], dtype=np.float32)
    target = _binary_gripper_targets(actions, len(records))
    train_indices = np.asarray([i for i, row in enumerate(records) if row["split"] == "train"])
    validation_indices = np.asarray(
        [i for i, row in enumerate(records) if row["split"] == "validation"]
    )
    if not len(train_indices) or not len(validation_indices):
        raise ValueError("both train and validation examples are required")
    train_groups = {records[i]["scene_group"] for i in train_indices}
    validation_groups = {records[i]["scene_group"] for i in validation_indices}
    if train_groups & validation_groups:
        raise ValueError("scene group crosses train/validation")
    sample_ids = [row["sample_id"] for row in records]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("duplicate sample ID")
    designs = _design_matrices(records, inputs, frozen)
    y_train, y_validation = target[train_indices], target[validation_indices]
    if set(y_train.tolist()) != {0, 1} or set(y_validation.tolist()) != {0, 1}:
        raise ValueError("both binary classes must occur in train and validation")

    started = datetime.now(UTC).isoformat()
    fit_summaries: dict[str, Any] = {}
    prediction_by_model: dict[str, np.ndarray] = {}
    parameter_arrays: dict[str, np.ndarray] = {}
    route_metrics: dict[str, Any] = {}
    for name, design in designs.items():
        train_x, validation_x, mean, std = _normalize(
            design[train_indices], design[validation_indices]
        )
        weight, bias, fit_info = _fit_logistic(train_x, y_train)
        logits = validation_x @ weight.T + bias
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probabilities = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        prediction_by_model[name] = probabilities
        fit_summaries[name] = {
            **fit_info,
            "input_dimension": int(design.shape[1]),
            "trainable_parameters": int(weight.size + bias.size),
            "selected_on_validation": False,
        }
        parameter_arrays[f"{name}_weight"] = weight
        parameter_arrays[f"{name}_bias"] = bias
        parameter_arrays[f"{name}_mean"] = mean
        parameter_arrays[f"{name}_std"] = std
        task_metrics = {}
        validation_records = [records[int(i)] for i in validation_indices]
        for task in TASKS:
            idx = np.asarray(
                [j for j, row in enumerate(validation_records) if row["task"] == task],
                dtype=np.int64,
            )
            if len(idx):
                task_metrics[task] = _metrics(y_validation[idx], probabilities[idx])
        route_metrics[name] = {
            "overall": _metrics(y_validation, probabilities),
            "macro_accuracy": float(
                np.mean([metric["accuracy"] for metric in task_metrics.values()])
            ),
            "macro_nll": float(np.mean([metric["nll"] for metric in task_metrics.values()])),
            "macro_brier": float(np.mean([metric["brier"] for metric in task_metrics.values()])),
            "macro_ece_15": float(np.mean([metric["ece_15"] for metric in task_metrics.values()])),
            "per_task": task_metrics,
        }

    primary = "task_state_text_temporal_video"
    baseline = "task_only"
    paired = _paired_group_bootstrap(
        y_validation,
        prediction_by_model[primary],
        prediction_by_model[baseline],
        [records[i]["scene_group"] for i in validation_indices],
    )

    output_dir.mkdir(parents=True)
    predictions_path = output_dir / "validation-predictions.jsonl"
    with predictions_path.open("w", encoding="utf-8", newline="\n") as stream:
        for local_index, source_index in enumerate(validation_indices):
            row = records[int(source_index)]
            record = {
                "sample_id": row["sample_id"],
                "task": row["task"],
                "episode_index": row["episode_index"],
                "query_frame_index": row["query_frame_index"],
                "scene_group": row["scene_group"],
                "target": int(y_validation[local_index]),
                "target_option": "close" if y_validation[local_index] else "open",
                "probabilities": {
                    name: values[local_index].tolist()
                    for name, values in prediction_by_model.items()
                },
            }
            stream.write(json.dumps(record, sort_keys=True) + "\n")
    parameter_path = output_dir / "linear-readouts.npz"
    np.savez_compressed(parameter_path, **parameter_arrays)
    metadata = {
        "schema_version": 1,
        "task": (
            "predict demonstrated binary gripper command at current query frame"
            if target_field == "action_targets"
            else "predict demonstrated binary gripper command one second after query frame"
        ),
        "options": ["open", "close"],
        "target_field": target_field,
        "target_offset_frames": int(sample_config.get("future_offset_frames", 0))
        if target_field == "future_action_targets"
        else 0,
        "label_contract": (
            "action dimension 11 (gripper_close) sign; negative=open, positive=close; zero rejected"
        ),
        "source_commit": __import__("subprocess")
        .check_output(["git", "rev-parse", "HEAD"], text=True)
        .strip(),
        "split_manifest_sha256": sample_config["split_manifest_sha256"],
        "samples_config_sha256": sha256_file(samples_dir / "config.json"),
        "sample_records_sha256": sha256_file(sample_records_path),
        "feature_cache_sha256": sha256_file(feature_dir / "frozen-features.npz"),
        "feature_cache_metadata_sha256": sha256_file(feature_dir / "result.json"),
        "validation_predictions_sha256": sha256_file(predictions_path),
        "linear_readouts_sha256": sha256_file(parameter_path),
        "seed": SEED,
        "optimizer": "full-batch torch LBFGS, strong_wolfe",
        "weight_decay": WEIGHT_DECAY,
        "early_stopping": False,
        "validation_checkpoint_selection": False,
        "input_routes": list(designs),
        "fit": fit_summaries,
        "validation_metrics": route_metrics,
        "paired_group_bootstrap_primary_vs_task_only": paired,
        "bootstrap": {
            "unit": "layout_style_scene_group",
            "replicates": BOOTSTRAP_REPLICATES,
            "seed": SEED,
        },
        "validation_labels_accessed_for_fixed_development_evaluation": True,
        "sealed_audit_accessed": False,
        "training_device": "cpu",
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "paid_compute_usd": 0,
        "run_started_utc": started,
        "run_completed_utc": datetime.now(UTC).isoformat(),
    }
    (output_dir / "run-metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--target-field",
        choices=("action_targets", "future_action_targets"),
        default="action_targets",
    )
    args = parser.parse_args()
    result = fit_run(args.samples, args.features, args.output, target_field=args.target_field)
    print(
        json.dumps(
            {"output": str(args.output), "validation_metrics": result["validation_metrics"]},
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
