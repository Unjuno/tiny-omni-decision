"""Fit matched late-fusion and branch-specific shared-latent readouts."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import random
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from scripts.pretrained_reuse.robocasa_multitask_model import RoboCasaMultiTaskReadout

SEED = 17
BATCH_SIZE = 64
MAX_EPOCHS = 40
EARLY_STOPPING_PATIENCE = 6
MIN_DELTA = 1e-4
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
GRADIENT_CLIP_NORM = 1.0


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_records(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def align_future_video_targets(
    records: list[dict],
    sample_video_feature_ids: np.ndarray,
    unique_video_features: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Align next-query visual targets without crossing task, episode, scene or split."""
    ids = np.asarray(sample_video_feature_ids, dtype=np.int64)
    features = np.asarray(unique_video_features, dtype=np.float32)
    if ids.shape != (len(records), 4):
        raise ValueError("sample_video_feature_ids must have shape [samples,4]")
    if features.ndim != 2 or features.shape[1] != 768 or not np.isfinite(features).all():
        raise ValueError("unique video features must be a finite [frames,768] matrix")
    if ids.min(initial=0) < 0 or ids.max(initial=-1) >= len(features):
        raise ValueError("sample video feature index is outside the feature table")
    row_index = {}
    for index, row in enumerate(records):
        key = (str(row["task"]), int(row["episode_index"]), int(row["query_frame_index"]))
        if key in row_index:
            raise ValueError("duplicate task/episode/query sample")
        row_index[key] = index

    targets = np.zeros((len(records), 768), dtype=np.float32)
    valid = np.zeros(len(records), dtype=bool)
    for index, row in enumerate(records):
        key = (str(row["task"]), int(row["episode_index"]), int(row["future_frame_index"]))
        target_index = row_index.get(key)
        if target_index is None:
            continue
        target_record = records[target_index]
        if (
            target_record["split"] != row["split"]
            or target_record["scene_group"] != row["scene_group"]
            or int(target_record["history_frame_indices"][-1])
            != int(row["future_frame_index"])
        ):
            raise ValueError("future video target crosses split, scene or time identity")
        targets[index] = features[int(ids[target_index, -1])]
        valid[index] = True
    if not np.isfinite(targets).all():
        raise ValueError("aligned future-video targets contain non-finite values")
    return targets, valid


def _smoke_indices(
    records: list[dict],
    stage_labels: np.ndarray,
    split: str,
    *,
    limit: int,
    seed: int,
) -> np.ndarray:
    """Select a tiny deterministic smoke subset covering each task and stage."""
    if split not in {"train", "validation"}:
        raise ValueError("smoke split must be train or validation")
    if len(records) != len(stage_labels) or limit < 1:
        raise ValueError("invalid smoke records, labels, or limit")
    eligible = [index for index, row in enumerate(records) if row["split"] == split]
    if len(eligible) <= limit:
        return np.asarray(eligible, dtype=np.int64)

    mandatory: set[int] = set()
    tasks = sorted({records[index]["task"] for index in eligible})
    for task in tasks:
        task_indices = [index for index in eligible if records[index]["task"] == task]
        task_stages = sorted(
            {int(stage_labels[index]) for index in task_indices if stage_labels[index] >= 0}
        )
        if task_stages:
            for stage in task_stages:
                mandatory.add(
                    next(index for index in task_indices if int(stage_labels[index]) == stage)
                )
        else:
            mandatory.add(task_indices[0])
    if len(mandatory) > limit:
        raise ValueError("smoke limit is too small to cover all tasks and stage classes")

    remaining = np.asarray([index for index in eligible if index not in mandatory], dtype=np.int64)
    generator = np.random.default_rng(seed)
    generator.shuffle(remaining)
    selected = sorted(mandatory | set(remaining[: limit - len(mandatory)].tolist()))
    return np.asarray(selected, dtype=np.int64)


def _mean_task_loss(loss_per_row: torch.Tensor, tasks: list[str]) -> torch.Tensor:
    losses = []
    task_array = np.asarray(tasks)
    for task in sorted(set(tasks)):
        row_indices = np.flatnonzero(task_array == task)
        index_tensor = torch.as_tensor(row_indices, device=loss_per_row.device)
        losses.append(loss_per_row.index_select(0, index_tensor).mean())
    return torch.stack(losses).mean()


def _batch_losses(outputs, targets, task_names):
    action_per_row = F.smooth_l1_loss(outputs["action"], targets["action"], reduction="none").mean(
        dim=-1
    )
    future_per_row = F.smooth_l1_loss(
        outputs["future_state"], targets["future_state"], reduction="none"
    ).mean(dim=-1)
    losses = {
        "action": _mean_task_loss(action_per_row, task_names),
        "future_state": _mean_task_loss(future_per_row, task_names),
    }
    stage_mask = targets["stage"].ge(0)
    if stage_mask.any():
        losses["stage"] = F.cross_entropy(
            outputs["stage_logits"][stage_mask], targets["stage"][stage_mask]
        )
    future_video_mask = targets["future_video_mask"]
    if future_video_mask.any():
        future_video_per_row = F.mse_loss(
            outputs["future_video"][future_video_mask],
            targets["future_video"][future_video_mask],
            reduction="none",
        ).mean(dim=-1)
        masked_tasks = [
            task for task, keep in zip(task_names, future_video_mask.tolist(), strict=True) if keep
        ]
        losses["future_video"] = _mean_task_loss(future_video_per_row, masked_tasks)
    return losses


def _per_task_future_video_mse(
    prediction_error: np.ndarray, valid_mask: np.ndarray, task_names: list[str]
) -> dict[str, dict[str, float | int | None]]:
    errors = np.asarray(prediction_error, dtype=np.float64)
    valid = np.asarray(valid_mask, dtype=bool)
    if errors.ndim != 2 or valid.shape != (len(errors),) or len(task_names) != len(errors):
        raise ValueError("future-video metric arrays have incompatible shapes")
    result = {}
    for task in sorted(set(task_names)):
        selected = (np.asarray(task_names) == task) & valid
        result[task] = {
            "count": int(selected.sum()),
            "mse": float(np.square(errors[selected]).mean()) if selected.any() else None,
        }
    return result


def _gradient_conflicts(losses, shared_parameters):
    gradients = {}
    norms = {}
    for name in ("action", "future_state", "stage", "future_video"):
        if name not in losses:
            continue
        values = torch.autograd.grad(
            losses[name], shared_parameters, retain_graph=True, allow_unused=True
        )
        flat = [
            (torch.zeros_like(parameter) if value is None else value).reshape(-1)
            for parameter, value in zip(shared_parameters, values, strict=True)
        ]
        vector = torch.cat(flat)
        gradients[name] = vector
        norms[name] = float(vector.norm().detach().cpu())
    cosines = {}
    names = list(gradients)
    for left_index, left in enumerate(names):
        for right in names[left_index + 1 :]:
            denominator = gradients[left].norm() * gradients[right].norm()
            value = torch.dot(gradients[left], gradients[right]) / denominator.clamp_min(1e-12)
            cosines[f"{left}_vs_{right}"] = float(value.detach().cpu())
    return {"gradient_norms": norms, "gradient_cosines": cosines}


def _expected_calibration_error(probabilities: np.ndarray, target: np.ndarray, bins: int = 15):
    confidence = probabilities.max(axis=1)
    prediction = probabilities.argmax(axis=1)
    correct = prediction == target
    result = 0.0
    for index in range(bins):
        low = index / bins
        high = (index + 1) / bins
        mask = (confidence >= low) & (confidence < high if index < bins - 1 else confidence <= high)
        if mask.any():
            result += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(result)


def _stage_metrics(logits: np.ndarray, target: np.ndarray, stage_names: list[str]):
    keep = target >= 0
    if not keep.any():
        return None
    labels = target[keep]
    selected = logits[keep]
    shifted = selected - selected.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    probabilities = exp / exp.sum(axis=1, keepdims=True)
    one_hot = np.eye(len(stage_names), dtype=np.float64)[labels]
    per_class_accuracy = [
        float((probabilities.argmax(axis=1)[labels == label] == label).mean())
        for label in range(len(stage_names))
        if (labels == label).any()
    ]
    return {
        "count": int(keep.sum()),
        "accuracy": float((probabilities.argmax(axis=1) == labels).mean()),
        "macro_accuracy_observed_classes": float(np.mean(per_class_accuracy)),
        "nll": float(
            -np.log(np.maximum(probabilities[np.arange(len(labels)), labels], 1e-12)).mean()
        ),
        "brier": float(np.square(probabilities - one_hot).sum(axis=1).mean()),
        "ece_15_bins": _expected_calibration_error(probabilities, labels),
        "mean_confidence": float(probabilities.max(axis=1).mean()),
        "class_names": stage_names,
    }


def _action_only_metrics(metrics: dict) -> dict:
    result = {
        key: value
        for key, value in metrics.items()
        if key
        in {
            "count",
            "macro_task_action_mae",
            "macro_task_action_normalized_mae",
            "macro_task_action_huber",
        }
    }
    result["task_metrics"] = {
        task: {
            key: value
            for key, value in task_values.items()
            if key in {"count", "action_mae", "action_rmse", "action_normalized_mae"}
        }
        for task, task_values in metrics["task_metrics"].items()
    }
    result["trained_outputs"] = ["action"]
    return result


def _make_evaluator(data, stats, records, stage_names, device, batch_size):
    def tensor_batch(indices: np.ndarray, control: str = "none"):
        index = torch.as_tensor(indices, dtype=torch.long, device=device)
        frame_ids = data["sample_video_feature_ids"].index_select(0, index)
        video = data["unique_video_features"][frame_ids]
        states = data["state_sequences"].index_select(0, index)
        texts = data["text_features"][data["sample_text_feature_ids"].index_select(0, index)]
        if control == "zero_video":
            video = torch.zeros_like(video)
        elif control == "zero_state":
            states = torch.zeros_like(states)
        elif control == "zero_text":
            texts = torch.zeros_like(texts)
        elif control == "reverse_time":
            video = video.flip(dims=[1])
            states = states.flip(dims=[1])
        action = data["action_targets"].index_select(0, index)
        future = data["future_state_targets"].index_select(0, index)
        stage = data["stage_labels"].index_select(0, index)
        future_video = data["future_video_targets"].index_select(0, index)
        future_video_mask = data["future_video_mask"].index_select(0, index)
        return (video, states, texts), {
            "action": (action - stats["action_mean"]) / stats["action_std"],
            "future_state": (future - stats["future_mean"]) / stats["future_std"],
            "stage": stage,
            "future_video": (future_video - stats["future_video_mean"])
            / stats["future_video_std"],
            "future_video_mask": future_video_mask,
        }

    def evaluate(model, indices, *, control="none", shuffle_video_ids=None):
        model.eval()
        output_arrays = {
            key: [] for key in ("action", "future_state", "stage_logits", "future_video")
        }
        target_arrays = {
            key: []
            for key in ("action", "future_state", "stage", "future_video", "future_video_mask")
        }
        task_names = [records[index]["task"] for index in indices]
        with torch.inference_mode():
            for start in range(0, len(indices), batch_size):
                batch_ids = indices[start : start + batch_size]
                controls = control
                (video, states, texts), targets = tensor_batch(batch_ids, controls)
                if shuffle_video_ids is not None:
                    shuffled_ids = torch.as_tensor(
                        shuffle_video_ids[start : start + len(batch_ids)],
                        dtype=torch.long,
                        device=device,
                    )
                    shuffled_frame_ids = data["sample_video_feature_ids"].index_select(
                        0, shuffled_ids
                    )
                    video = data["unique_video_features"][shuffled_frame_ids]
                outputs = model(video, states, texts)
                for key in output_arrays:
                    output_arrays[key].append(outputs[key].detach().cpu().numpy())
                for key in target_arrays:
                    target_arrays[key].append(targets[key].detach().cpu().numpy())
        predicted = {key: np.concatenate(value) for key, value in output_arrays.items()}
        target = {key: np.concatenate(value) for key, value in target_arrays.items()}
        predicted_action = predicted["action"] * stats["action_std_np"] + stats["action_mean_np"]
        predicted_future = (
            predicted["future_state"] * stats["future_std_np"] + stats["future_mean_np"]
        )
        true_action = (
            data["action_targets"]
            .index_select(0, torch.as_tensor(indices, device=device))
            .cpu()
            .numpy()
        )
        true_future = (
            data["future_state_targets"]
            .index_select(0, torch.as_tensor(indices, device=device))
            .cpu()
            .numpy()
        )
        action_error = predicted_action - true_action
        future_error = predicted_future - true_future
        future_video_mask = target["future_video_mask"].astype(bool)
        true_future_video_normalized = target["future_video"]
        future_video_error = predicted["future_video"] - true_future_video_normalized
        task_metrics = {}
        for task in sorted(set(task_names)):
            mask = np.asarray([name == task for name in task_names])
            task_video_mask = mask & future_video_mask
            task_metrics[task] = {
                "count": int(mask.sum()),
                "action_mae": float(np.abs(action_error[mask]).mean()),
                "action_rmse": float(np.sqrt(np.square(action_error[mask]).mean())),
                "action_normalized_mae": float(
                    np.abs((predicted["action"] - target["action"])[mask]).mean()
                ),
                "future_state_mae": float(np.abs(future_error[mask]).mean()),
                "future_state_normalized_mae": float(
                    np.abs((predicted["future_state"] - target["future_state"])[mask]).mean()
                ),
                "future_video_count": int(task_video_mask.sum()),
                "future_video_normalized_mse": (
                    float(np.square(future_video_error[task_video_mask]).mean())
                    if task_video_mask.any()
                    else None
                ),
            }

        def smooth_l1_mean(prediction, truth, mask=None):
            delta = np.abs(prediction - truth)
            values = np.where(delta < 1.0, 0.5 * delta**2, delta - 0.5).mean(axis=1)
            return float(values.mean() if mask is None else values[mask].mean())

        task_action_losses = []
        task_future_losses = []
        task_future_video_losses = []
        for task in sorted(set(task_names)):
            mask = np.asarray([name == task for name in task_names])
            task_action_losses.append(smooth_l1_mean(predicted["action"], target["action"], mask))
            task_future_losses.append(
                smooth_l1_mean(predicted["future_state"], target["future_state"], mask)
            )
            task_mask = mask & future_video_mask
            if task_mask.any():
                task_future_video_losses.append(
                    float(np.square(future_video_error[task_mask]).mean())
                )

        stage_metric = _stage_metrics(predicted["stage_logits"], target["stage"], stage_names)
        future_video_task_mse = _per_task_future_video_mse(
            future_video_error, future_video_mask, task_names
        )
        task_losses = {}
        for task in sorted(set(task_names)):
            mask = np.asarray([name == task for name in task_names])
            task_video_mask = mask & future_video_mask
            task_losses[task] = {
                "action_huber": smooth_l1_mean(
                    predicted["action"],
                    target["action"],
                    mask,
                ),
                "future_state_huber": smooth_l1_mean(
                    predicted["future_state"],
                    target["future_state"],
                    mask,
                ),
                "future_video_mse": future_video_task_mse[task]["mse"],
            }
        metrics = {
            "count": len(indices),
            "task_metrics": task_metrics,
            "macro_task_action_mae": float(
                np.mean([values["action_mae"] for values in task_metrics.values()])
            ),
            "macro_task_action_normalized_mae": float(
                np.mean([values["action_normalized_mae"] for values in task_metrics.values()])
            ),
            "macro_task_action_huber": float(np.mean(task_action_losses)),
            "macro_task_future_state_mae": float(
                np.mean([values["future_state_mae"] for values in task_metrics.values()])
            ),
            "macro_task_future_state_huber": float(np.mean(task_future_losses)),
            "macro_task_future_video_mse": (
                float(np.mean(task_future_video_losses)) if task_future_video_losses else None
            ),
            "future_video_target_count": int(future_video_mask.sum()),
            "stage": stage_metric,
            "task_loss": task_losses,
        }
        return metrics, predicted, target

    return tensor_batch, evaluate


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_experiments(
    *,
    samples_dir: Path,
    features_dir: Path,
    output_dir: Path,
    device_name: str = "cuda",
    smoke: bool = False,
) -> dict:
    if output_dir.exists():
        raise FileExistsError(output_dir)
    started_utc = datetime.now(UTC)
    start_time = time.perf_counter()
    sample_config = json.loads((samples_dir / "config.json").read_text(encoding="utf-8"))
    feature_result = json.loads((features_dir / "result.json").read_text(encoding="utf-8"))
    if feature_result["source_samples_config_sha256"] != sha256_file(samples_dir / "config.json"):
        raise ValueError("feature cache was generated from a different sample config")
    records = _read_records(samples_dir / "records.jsonl")
    feature_records = _read_records(features_dir / "records.jsonl")
    if sha256_file(features_dir / "frozen-features.npz") != feature_result["feature_cache_sha256"]:
        raise ValueError("feature cache checksum mismatch")
    if sha256_file(features_dir / "records.jsonl") != feature_result["records_sha256"]:
        raise ValueError("feature-record checksum mismatch")
    if sha256_file(samples_dir / "records.jsonl") != feature_result["source_records_sha256"]:
        raise ValueError("sample-record checksum mismatch")
    if [row["sample_id"] for row in records] != [row["sample_id"] for row in feature_records]:
        raise ValueError("sample records differ from frozen feature-cache records")
    if len(records) != sample_config["samples"]:
        raise ValueError("sample count differs from sample config")

    source = np.load(samples_dir / "targets-and-inputs.npz", allow_pickle=False)
    cache = np.load(features_dir / "frozen-features.npz", allow_pickle=False)
    n = len(records)
    if cache["sample_video_feature_ids"].shape != (n, 4):
        raise ValueError("video feature index shape mismatch")
    if cache["sample_text_feature_ids"].shape != (n,):
        raise ValueError("text feature index shape mismatch")
    if source["state_sequences"].shape != (n, 4, 16):
        raise ValueError("state feature shape mismatch")
    if source["action_targets"].shape != (n, 12):
        raise ValueError("action target shape mismatch")
    if source["future_state_targets"].shape != (n, 16):
        raise ValueError("future-state target shape mismatch")

    train_indices = np.asarray([i for i, row in enumerate(records) if row["split"] == "train"])
    validation_indices = np.asarray(
        [i for i, row in enumerate(records) if row["split"] == "validation"]
    )
    if not len(train_indices) or not len(validation_indices):
        raise ValueError("empty train or validation split")
    train_groups = {records[i]["scene_group"] for i in train_indices}
    validation_groups = {records[i]["scene_group"] for i in validation_indices}
    if train_groups & validation_groups:
        raise ValueError("scene leakage between train and validation")
    if len({record["sample_id"] for record in records}) != len(records):
        raise ValueError("duplicate sample IDs")

    stage_vocab = sample_config["stage_vocabulary_train_only"]
    stage_ids = sorted(int(key) for key in stage_vocab)
    raw_to_class = {raw_id: index for index, raw_id in enumerate(stage_ids)}
    raw_stage = source["stage_ids"].astype(np.int64)
    stage_labels = np.full_like(raw_stage, -1)
    for row_index, raw_id in enumerate(raw_stage):
        if raw_id >= 0:
            if int(raw_id) not in raw_to_class:
                raise ValueError("validation stage label absent from train-only vocabulary")
            stage_labels[row_index] = raw_to_class[int(raw_id)]
    stage_names = [stage_vocab[str(raw_id)] for raw_id in stage_ids]

    action_targets = source["action_targets"].astype(np.float32)
    future_targets = source["future_state_targets"].astype(np.float32)
    state_sequences = source["state_sequences"].astype(np.float32)
    for name, values in (
        ("video features", cache["unique_video_features"]),
        ("text features", cache["text_features"]),
        ("state sequences", state_sequences),
        ("action targets", action_targets),
        ("future-state targets", future_targets),
    ):
        if not np.isfinite(values).all():
            raise ValueError(f"non-finite values in {name}")
    future_video_targets, future_video_mask = align_future_video_targets(
        records, cache["sample_video_feature_ids"], cache["unique_video_features"]
    )
    future_video_train_indices = train_indices[future_video_mask[train_indices]]
    if not len(future_video_train_indices):
        raise ValueError("training split has no next-query video targets")
    future_video_mean_np = future_video_targets[future_video_train_indices].mean(axis=0)
    future_video_std_np = np.maximum(
        future_video_targets[future_video_train_indices].std(axis=0), 1e-6
    )
    action_mean_np = action_targets[train_indices].mean(axis=0)
    action_std_np = np.maximum(action_targets[train_indices].std(axis=0), 1e-6)
    future_mean_np = future_targets[train_indices].mean(axis=0)
    future_std_np = np.maximum(future_targets[train_indices].std(axis=0), 1e-6)
    state_mean = state_sequences[train_indices].mean(axis=(0, 1))
    state_std = np.maximum(state_sequences[train_indices].std(axis=(0, 1)), 1e-6)
    normalized_states = (state_sequences - state_mean) / state_std

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    torch.set_num_threads(2)
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    data = {
        "unique_video_features": torch.as_tensor(
            cache["unique_video_features"].astype(np.float32), device=device
        ),
        "sample_video_feature_ids": torch.as_tensor(
            cache["sample_video_feature_ids"].astype(np.int64), device=device
        ),
        "text_features": torch.as_tensor(cache["text_features"].astype(np.float32), device=device),
        "sample_text_feature_ids": torch.as_tensor(
            cache["sample_text_feature_ids"].astype(np.int64), device=device
        ),
        "state_sequences": torch.as_tensor(normalized_states, device=device),
        "action_targets": torch.as_tensor(action_targets, device=device),
        "future_state_targets": torch.as_tensor(future_targets, device=device),
        "stage_labels": torch.as_tensor(stage_labels, dtype=torch.long, device=device),
        "future_video_targets": torch.as_tensor(future_video_targets, device=device),
        "future_video_mask": torch.as_tensor(future_video_mask, dtype=torch.bool, device=device),
    }
    stats = {
        "action_mean": torch.as_tensor(action_mean_np, device=device),
        "action_std": torch.as_tensor(action_std_np, device=device),
        "future_mean": torch.as_tensor(future_mean_np, device=device),
        "future_std": torch.as_tensor(future_std_np, device=device),
        "future_video_mean": torch.as_tensor(future_video_mean_np, device=device),
        "future_video_std": torch.as_tensor(future_video_std_np, device=device),
        "action_mean_np": action_mean_np,
        "action_std_np": action_std_np,
        "future_mean_np": future_mean_np,
        "future_std_np": future_std_np,
        "future_video_mean_np": future_video_mean_np,
        "future_video_std_np": future_video_std_np,
    }
    tensor_batch, evaluate = _make_evaluator(data, stats, records, stage_names, device, BATCH_SIZE)

    output_dir.mkdir(parents=True)
    config = {
        "schema_version": 1,
        "started_utc": started_utc.isoformat(),
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "runner_sha256": sha256_file(Path(__file__)),
        "model_source_sha256": sha256_file(Path(__file__).with_name("robocasa_multitask_model.py")),
        "sample_config_sha256": sha256_file(samples_dir / "config.json"),
        "sample_records_sha256": sha256_file(samples_dir / "records.jsonl"),
        "feature_cache_sha256": feature_result["feature_cache_sha256"],
        "split_hash": sample_config["split_hash"],
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "max_epochs": 2 if smoke else MAX_EPOCHS,
        "early_stopping_patience": 2 if smoke else EARLY_STOPPING_PATIENCE,
        "min_delta": MIN_DELTA,
        "selector": "minimum validation macro-task normalized action SmoothL1",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "gradient_clip_norm": GRADIENT_CLIP_NORM,
        "state_normalization": "train-only per-channel mean/std",
        "action_normalization": "train-only per-channel mean/std",
        "future_state_normalization": "train-only per-channel mean/std",
        "future_video_normalization": (
            "train-only per-channel mean/std on aligned next-query features"
        ),
        "loss_weights": {
            "action": 1.0,
            "future_state": 1.0,
            "stage": 1.0,
            "future_video": 1.0,
        },
        "loss_reduction": "mean per task present in minibatch, then mean across tasks",
        "stage_vocabulary_train_only": stage_vocab,
        "stage_label_origin": "simulator-derived and masked when absent",
        "fixed_input_order": [
            "4 left-agentview DINOv2 frames",
            "4 proprio states",
            "MiniLM instruction",
        ],
        "input_frame_interval_seconds": 1,
        "temporally_shuffled_and_zeroed_validation_controls": [
            "zero_video",
            "zero_state",
            "zero_text",
            "shuffle_video_within_task",
            "reverse_time",
        ],
        "no_publisher_target_or_sealed_audit_loaded": True,
        "smoke": smoke,
        "counts": {
            "all_samples": len(records),
            "train_samples": len(train_indices),
            "validation_samples": len(validation_indices),
            "train_scene_groups": len(train_groups),
            "validation_scene_groups": len(validation_groups),
            "stage_labeled_train": int((stage_labels[train_indices] >= 0).sum()),
            "stage_labeled_validation": int((stage_labels[validation_indices] >= 0).sum()),
            "future_video_target_train": int(future_video_mask[train_indices].sum()),
            "future_video_target_validation": int(future_video_mask[validation_indices].sum()),
            "per_task_train": {
                task: sum(records[i]["task"] == task for i in train_indices)
                for task in sorted({row["task"] for row in records})
            },
            "per_task_validation": {
                task: sum(records[i]["task"] == task for i in validation_indices)
                for task in sorted({row["task"] for row in records})
            },
        },
        "frozen_parameter_count": feature_result["dino_parameters_frozen"]
        + feature_result["text_parameters_frozen"],
        "frozen_encoders": {
            "dinov2_small_sha256": feature_result["dino_checkpoint_sha256"],
            "dinov2_parameters": feature_result["dino_parameters_frozen"],
            "minilm_l3_sha256": feature_result["text_checkpoint_sha256"],
            "minilm_parameters": feature_result["text_parameters_frozen"],
        },
        "environment": {
            "python": platform.python_version(),
            "versions": {
                package: importlib.metadata.version(package)
                for package in ("torch", "numpy", "transformers", "Pillow", "av")
            },
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        },
    }
    _write_json(output_dir / "config.json", config)

    arms = [
        {"name": "late_fusion_multitask", "fusion": "late", "objectives": "multi"},
        {
            "name": "cross_attention_multitask",
            "fusion": "cross_attention",
            "objectives": "multi",
        },
        {
            "name": "cross_attention_action_only",
            "fusion": "cross_attention",
            "objectives": "action_only",
        },
    ]
    if smoke:
        train_indices = _smoke_indices(
            records, stage_labels, "train", limit=128, seed=SEED
        )
        validation_indices = _smoke_indices(
            records, stage_labels, "validation", limit=64, seed=SEED + 1
        )
        batch_size = 32
        epochs = 2
        patience = 2
    else:
        batch_size = BATCH_SIZE
        epochs = MAX_EPOCHS
        patience = EARLY_STOPPING_PATIENCE
    config["effective_fit"] = {
        "train_samples": len(train_indices),
        "validation_samples": len(validation_indices),
        "batch_size": batch_size,
        "max_epochs": epochs,
        "early_stopping_patience": patience,
        "fit_scene_groups_train": len({records[i]["scene_group"] for i in train_indices}),
        "fit_scene_groups_validation": len({records[i]["scene_group"] for i in validation_indices}),
    }
    _write_json(output_dir / "config.json", config)

    results = {}
    for arm in arms:
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        model = RoboCasaMultiTaskReadout(stage_classes=len(stage_names), fusion=arm["fusion"]).to(
            device
        )
        total_parameters = sum(parameter.numel() for parameter in model.parameters())
        trainable_parameters = sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        )
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
        )
        arm_dir = output_dir / arm["name"]
        arm_dir.mkdir()
        best_score = float("inf")
        best_epoch = None
        best_state_snapshot = None
        stale_epochs = 0
        history = []
        conflict_epochs = {1, 5, 10, 20, 30, 40}
        shared_parameters = model.shared_parameters()

        for epoch in range(1, epochs + 1):
            model.train()
            permutation = np.random.default_rng(SEED + epoch).permutation(train_indices)
            epoch_losses = {
                key: [] for key in ("action", "future_state", "stage", "future_video", "total")
            }
            conflict_summary = None
            for batch_start in range(0, len(permutation), batch_size):
                batch_indices = permutation[batch_start : batch_start + batch_size]
                (video, states, texts), targets = tensor_batch(batch_indices)
                outputs = model(video, states, texts)
                batch_tasks = [records[index]["task"] for index in batch_indices]
                losses = _batch_losses(outputs, targets, batch_tasks)
                if arm["objectives"] == "action_only":
                    total_loss = losses["action"]
                else:
                    total_loss = losses["action"] + losses["future_state"]
                    if "stage" in losses:
                        total_loss = total_loss + losses["stage"]
                    if "future_video" in losses:
                        total_loss = total_loss + losses["future_video"]
                if not torch.isfinite(total_loss):
                    raise FloatingPointError("non-finite training loss")
                if (
                    arm["objectives"] == "multi"
                    and epoch in conflict_epochs
                    and conflict_summary is None
                    and ("stage" in losses or "future_video" in losses)
                ):
                    conflict_summary = _gradient_conflicts(losses, shared_parameters)
                optimizer.zero_grad(set_to_none=True)
                total_loss.backward()
                gradient_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), GRADIENT_CLIP_NORM
                )
                if not torch.isfinite(gradient_norm):
                    raise FloatingPointError("non-finite gradient norm")
                optimizer.step()
                epoch_losses["action"].append(float(losses["action"].detach().cpu()))
                epoch_losses["future_state"].append(float(losses["future_state"].detach().cpu()))
                if "stage" in losses:
                    epoch_losses["stage"].append(float(losses["stage"].detach().cpu()))
                if "future_video" in losses:
                    epoch_losses["future_video"].append(
                        float(losses["future_video"].detach().cpu())
                    )
                epoch_losses["total"].append(float(total_loss.detach().cpu()))

            train_metrics, _, _ = evaluate(model, train_indices)
            validation_metrics, _, _ = evaluate(model, validation_indices)
            if arm["objectives"] == "action_only":
                train_metrics = _action_only_metrics(train_metrics)
                validation_metrics = _action_only_metrics(validation_metrics)
            selector = validation_metrics["macro_task_action_huber"]
            record = {
                "epoch": epoch,
                "train_minibatch_losses": {
                    key: float(np.mean(value)) if value else None
                    for key, value in epoch_losses.items()
                },
                "train_metrics": train_metrics,
                "validation_metrics": validation_metrics,
                "selected_score": selector,
                "best_epoch_so_far": best_epoch,
                "best_score_so_far": best_score,
                "gradient_conflict": conflict_summary,
                "update_steps": int(np.ceil(len(permutation) / batch_size)) * epoch,
            }
            history.append(record)
            if selector < best_score - MIN_DELTA:
                best_score = selector
                best_epoch = epoch
                stale_epochs = 0
                record["best_epoch_so_far"] = best_epoch
                record["best_score_so_far"] = best_score
                best_state_snapshot = {
                    name: value.detach().cpu().clone() for name, value in model.state_dict().items()
                }
                torch.save(best_state_snapshot, arm_dir / "best.pt")
            else:
                stale_epochs += 1
            with (arm_dir / "history.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
            if stale_epochs >= patience:
                break

        torch.save(model.state_dict(), arm_dir / "final.pt")
        best_model = RoboCasaMultiTaskReadout(
            stage_classes=len(stage_names), fusion=arm["fusion"]
        ).to(device)
        best_model.load_state_dict(
            torch.load(arm_dir / "best.pt", map_location=device, weights_only=True)
        )
        if best_state_snapshot is None or any(
            not torch.equal(best_state_snapshot[name], value.detach().cpu())
            for name, value in best_model.state_dict().items()
        ):
            raise AssertionError("best checkpoint reload differs from saved selected weights")
        selected_metrics, selected_predictions, selected_targets = evaluate(
            best_model, validation_indices
        )
        if arm["objectives"] == "action_only":
            selected_metrics = _action_only_metrics(selected_metrics)
        selected_ids = [records[index]["sample_id"] for index in validation_indices]
        predictions_path = arm_dir / "validation-predictions.jsonl"
        with predictions_path.open("w", encoding="utf-8") as stream:
            for row_index, sample_id in enumerate(selected_ids):
                sample_index = validation_indices[row_index]
                item = {
                    "sample_id": sample_id,
                    "action_target_normalized": selected_targets["action"][row_index].tolist(),
                    "action_prediction_normalized": selected_predictions["action"][
                        row_index
                    ].tolist(),
                    "action_target_raw": data["action_targets"][sample_index].cpu().tolist(),
                    "action_prediction_raw": (
                        selected_predictions["action"][row_index] * action_std_np + action_mean_np
                    ).tolist(),
                }
                if arm["objectives"] == "multi":
                    item.update(
                        {
                            "future_state_target_normalized": selected_targets["future_state"][
                                row_index
                            ].tolist(),
                            "future_state_prediction_normalized": selected_predictions[
                                "future_state"
                            ][row_index].tolist(),
                            "stage_target": int(selected_targets["stage"][row_index]),
                            "stage_logits": selected_predictions["stage_logits"][
                                row_index
                            ].tolist(),
                            "future_video_target_present": bool(
                                selected_targets["future_video_mask"][row_index]
                            ),
                            "future_video_normalized_mse": (
                                float(
                                    np.square(
                                        selected_predictions["future_video"][row_index]
                                        - selected_targets["future_video"][row_index]
                                    ).mean()
                                )
                                if selected_targets["future_video_mask"][row_index]
                                else None
                            ),
                        }
                    )
                stream.write(json.dumps(item, sort_keys=True) + "\n")

        controls = {}
        rng = np.random.default_rng(SEED)
        validation_tasks = np.asarray([records[index]["task"] for index in validation_indices])
        shuffle_positions = np.arange(len(validation_indices))
        for task in sorted(set(validation_tasks)):
            positions = np.flatnonzero(validation_tasks == task)
            shuffled = positions.copy()
            rng.shuffle(shuffled)
            shuffle_positions[positions] = shuffled
        for control in ("zero_video", "zero_state", "zero_text", "reverse_time"):
            metrics = evaluate(best_model, validation_indices, control=control)[0]
            controls[control] = (
                _action_only_metrics(metrics) if arm["objectives"] == "action_only" else metrics
            )
        shuffled_metrics = evaluate(
            best_model,
            validation_indices,
            shuffle_video_ids=validation_indices[shuffle_positions],
        )[0]
        controls["shuffle_video_within_task"] = (
            _action_only_metrics(shuffled_metrics)
            if arm["objectives"] == "action_only"
            else shuffled_metrics
        )

        arm_result = {
            **arm,
            "total_readout_parameters": total_parameters,
            "trainable_readout_parameters": trainable_parameters,
            "trainable_parameter_tensor_bytes_fp32": trainable_parameters * 4,
            "best_epoch": best_epoch,
            "best_checkpoint_reload_exact": True,
            "completed_epochs": len(history),
            "updates_to_best": best_epoch * int(np.ceil(len(train_indices) / batch_size)),
            "total_update_steps": len(history) * int(np.ceil(len(train_indices) / batch_size)),
            "best_validation_metrics": selected_metrics,
            "validation_controls": controls,
            "best_checkpoint_sha256": sha256_file(arm_dir / "best.pt"),
            "final_checkpoint_sha256": sha256_file(arm_dir / "final.pt"),
            "validation_predictions_sha256": sha256_file(predictions_path),
            "history_sha256": sha256_file(arm_dir / "history.jsonl"),
        }
        _write_json(arm_dir / "result.json", arm_result)
        results[arm["name"]] = arm_result

    validation_future_state_target = (
        future_targets[validation_indices] - future_mean_np
    ) / future_std_np
    validation_state_persistence = (
        state_sequences[validation_indices, -1] - future_mean_np
    ) / future_std_np
    validation_future_state_tasks = [records[index]["task"] for index in validation_indices]
    validation_future_video_indices = validation_indices[
        future_video_mask[validation_indices]
    ]
    validation_video_ids = cache["sample_video_feature_ids"][
        validation_future_video_indices, -1
    ]
    validation_future_video_target = (
        future_video_targets[validation_future_video_indices] - future_video_mean_np
    ) / future_video_std_np
    validation_video_persistence = (
        cache["unique_video_features"][validation_video_ids].astype(np.float32)
        - future_video_mean_np
    ) / future_video_std_np
    validation_future_video_tasks = [
        records[index]["task"] for index in validation_future_video_indices
    ]
    predictive_baselines = {
        "future_state": {
            "target_count": len(validation_indices),
            "normalized_mse_train_mean": float(np.square(validation_future_state_target).mean()),
            "normalized_mse_persistence": float(
                np.square(validation_state_persistence - validation_future_state_target).mean()
            ),
            "per_task": {},
        },
        "future_video": {
            "target_count": len(validation_future_video_indices),
            "coverage_of_validation": len(validation_future_video_indices)
            / len(validation_indices),
            "normalized_mse_train_mean": float(np.square(validation_future_video_target).mean()),
            "normalized_mse_persistence": float(
                np.square(validation_video_persistence - validation_future_video_target).mean()
            ),
            "per_task": {},
        },
    }
    for task in sorted(set(validation_future_state_tasks)):
        mask = np.asarray([name == task for name in validation_future_state_tasks])
        predictive_baselines["future_state"]["per_task"][task] = {
            "count": int(mask.sum()),
            "normalized_mse_train_mean": float(
                np.square(validation_future_state_target[mask]).mean()
            ),
            "normalized_mse_persistence": float(
                np.square(
                    validation_state_persistence[mask] - validation_future_state_target[mask]
                ).mean()
            ),
        }
    for task in sorted(set(validation_future_video_tasks)):
        mask = np.asarray([name == task for name in validation_future_video_tasks])
        predictive_baselines["future_video"]["per_task"][task] = {
            "count": int(mask.sum()),
            "normalized_mse_train_mean": float(
                np.square(validation_future_video_target[mask]).mean()
            ),
            "normalized_mse_persistence": float(
                np.square(
                    validation_video_persistence[mask] - validation_future_video_target[mask]
                ).mean()
            ),
        }

    summary = {
        "schema_version": 1,
        "status": "COMPLETED_SMOKE_ONLY" if smoke else "COMPLETED_DEVELOPMENT_VALIDATION",
        "started_utc": started_utc.isoformat(),
        "finished_utc": datetime.now(UTC).isoformat(),
        "elapsed_seconds": time.perf_counter() - start_time,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "peak_vram_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
        "config": config,
        "arms": results,
        "predictive_baselines": predictive_baselines,
        "quality_claim": (
            "task-specific development validation only; no publisher test or sealed audit"
        ),
        "product_promotion": False,
    }
    _write_json(output_dir / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    result = run_experiments(
        samples_dir=args.samples,
        features_dir=args.features,
        output_dir=args.output,
        device_name=args.device,
        smoke=args.smoke,
    )
    print(
        json.dumps(
            {"status": result["status"], "elapsed_seconds": result["elapsed_seconds"]},
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
