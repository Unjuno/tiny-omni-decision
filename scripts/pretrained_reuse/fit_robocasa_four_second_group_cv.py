"""Train-only, scene-grouped cross-validation of 4-second frozen-video latent prediction."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from scripts.pretrained_reuse.audit_robocasa_temporal_horizon_support import (
    audit as audit_temporal_support,
)
from scripts.pretrained_reuse.audit_robocasa_temporal_horizon_support import (
    match_horizon_pairs,
    train_rows_and_indices,
)

SEED = 17
HORIZON_FRAMES = 80
OUTER_FOLDS = 5
INNER_VALIDATION_FOLDS = 10
MAX_EPOCHS = 50
PATIENCE = 8
MIN_DELTA = 1e-4
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
BOOTSTRAP_REPLICATES = 2000


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def group_folds(rows: list[dict[str, Any]], n_splits: int, seed: int) -> dict[str, int]:
    """Assign whole scenes to folds while balancing per-task row counts."""
    if n_splits < 2 or not rows:
        raise ValueError("at least two folds and nonempty rows are required")
    task_names = sorted({str(row["task"]) for row in rows})
    group_counts: dict[str, np.ndarray] = {}
    for row in rows:
        group = str(row["scene_group"])
        task_index = task_names.index(str(row["task"]))
        group_counts.setdefault(group, np.zeros(len(task_names), dtype=np.float64))[task_index] += 1
    if len(group_counts) < n_splits:
        raise ValueError("fewer scene groups than folds")
    total = np.sum(list(group_counts.values()), axis=0)
    target = total / n_splits
    counts = np.zeros((n_splits, len(task_names)), dtype=np.float64)
    assignments: dict[str, int] = {}
    tie_break = {
        group: hashlib.sha256(f"{seed}:{group}".encode()).hexdigest()
        for group in group_counts
    }
    ordered = sorted(
        group_counts,
        key=lambda group: (-float(group_counts[group].sum()), tie_break[group]),
    )
    for group in ordered:
        vector = group_counts[group]
        costs = []
        for fold in range(n_splits):
            candidate = counts.copy()
            candidate[fold] += vector
            normalized_error = (candidate - target[None, :]) / np.maximum(target[None, :], 1.0)
            costs.append(float(np.square(normalized_error).sum()))
        selected = int(np.argmin(costs))
        counts[selected] += vector
        assignments[group] = selected
    if len(set(assignments.values())) != n_splits:
        raise ValueError("group fold assignment left at least one fold empty")
    return assignments


def scene_bootstrap_difference(
    squared_error_left: np.ndarray,
    squared_error_right: np.ndarray,
    groups: list[str],
    *,
    seed: int = SEED,
    replicates: int = BOOTSTRAP_REPLICATES,
) -> dict[str, Any]:
    """Paired scene-cluster bootstrap for mean left-minus-right squared error."""
    left = np.asarray(squared_error_left, dtype=np.float64)
    right = np.asarray(squared_error_right, dtype=np.float64)
    if left.shape != right.shape or left.ndim != 1 or len(groups) != len(left) or not len(left):
        raise ValueError("bootstrap inputs must be aligned nonempty vectors")
    if not np.isfinite(left).all() or not np.isfinite(right).all() or replicates < 1:
        raise ValueError("bootstrap inputs must be finite and replicates positive")
    group_to_rows: dict[str, list[int]] = defaultdict(list)
    for index, group in enumerate(groups):
        group_to_rows[str(group)].append(index)
    unique_groups = sorted(group_to_rows)
    if len(unique_groups) < 2:
        raise ValueError("at least two independent scene groups are required")
    generator = np.random.default_rng(seed)
    differences = np.empty(replicates, dtype=np.float64)
    for iteration in range(replicates):
        sampled = generator.choice(unique_groups, size=len(unique_groups), replace=True)
        selected = np.fromiter(
            (index for group in sampled for index in group_to_rows[str(group)]), dtype=np.int64
        )
        differences[iteration] = (left[selected] - right[selected]).mean()
    return {
        "group_count": len(unique_groups),
        "replicates": replicates,
        "seed": seed,
        "mean_difference": float((left - right).mean()),
        "percentile_95_ci": np.quantile(differences, [0.025, 0.975]).tolist(),
    }


def _normalize_fit(values: np.ndarray, train_indices: np.ndarray, axes: tuple[int, ...]):
    mean = np.asarray(values[train_indices], dtype=np.float64).mean(axis=axes).astype(np.float32)
    std = np.asarray(values[train_indices], dtype=np.float64).std(axis=axes).astype(np.float32)
    std[std < 1e-5] = 1.0
    return mean, std


def _normalize(values: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    result = (values.astype(np.float32) - mean) / std
    if not np.isfinite(result).all():
        raise ValueError("normalization produced non-finite values")
    return result.astype(np.float32, copy=False)


class FourSecondVideoPredictor:
    """Lazy Torch model for one shared-latent, frozen-feature prediction head."""

    @staticmethod
    def build(torch):
        from torch import nn

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.video_lstm = nn.LSTM(768, 48, batch_first=True)
                self.state_lstm = nn.LSTM(16, 48, batch_first=True)
                self.video_projection = nn.Linear(48, 64)
                self.state_projection = nn.Linear(48, 64)
                self.text_projection = nn.Sequential(nn.Linear(384, 64), nn.GELU())
                self.modality_embedding = nn.Embedding(3, 64)
                self.temporal_embedding = nn.Parameter(torch.empty(1, 4, 64))
                nn.init.normal_(self.temporal_embedding, std=0.02)
                self.latent_queries = nn.Parameter(torch.empty(1, 2, 64))
                nn.init.normal_(self.latent_queries, std=0.02)
                self.cross_attention = nn.MultiheadAttention(64, 4, batch_first=True)
                self.attention_norm = nn.LayerNorm(64)
                self.feed_forward = nn.Sequential(
                    nn.Linear(64, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 64)
                )
                self.output_norm = nn.LayerNorm(64)
                self.future_video_head = nn.Linear(64, 768)

            def forward(self, video, state, instruction):
                video_sequence, _ = self.video_lstm(video)
                state_sequence, _ = self.state_lstm(state)
                modality = self.modality_embedding.weight
                video_tokens = self.video_projection(video_sequence) + self.temporal_embedding
                video_tokens = video_tokens + modality[0]
                state_tokens = self.state_projection(state_sequence) + self.temporal_embedding
                state_tokens = state_tokens + modality[1]
                text_token = self.text_projection(instruction).unsqueeze(1) + modality[2]
                observations = torch.cat((video_tokens, state_tokens, text_token), dim=1)
                query = self.latent_queries.expand(len(video), -1, -1)
                attended, _ = self.cross_attention(
                    query, observations, observations, need_weights=False
                )
                latent = self.attention_norm(query + attended)
                shared = self.output_norm(latent + self.feed_forward(latent)).mean(dim=1)
                return self.future_video_head(shared)

        return Model


def _load_train_pairs(samples_dir: Path, features_dir: Path) -> dict[str, Any]:
    support = audit_temporal_support(samples_dir, features_dir)
    feature_records = features_dir / "records.jsonl"
    rows, sample_indices = train_rows_and_indices(feature_records)
    sample_config = json.loads((samples_dir / "config.json").read_text(encoding="utf-8"))
    with np.load(features_dir / "frozen-features.npz", allow_pickle=False) as cache:
        unique_video = cache["unique_video_features"].astype(np.float32)
        video_ids = cache["sample_video_feature_ids"].astype(np.int64)
        text = cache["text_features"].astype(np.float32)
        text_ids = cache["sample_text_feature_ids"].astype(np.int64)
    with np.load(samples_dir / "targets-and-inputs.npz", allow_pickle=False) as targets:
        states_all = targets["state_sequences"].astype(np.float32)
    index = np.asarray(sample_indices, dtype=np.int64)
    if (
        len(rows) != int(sample_config["train_samples"])
        or video_ids.shape != (int(sample_config["samples"]), 4)
        or text_ids.shape != (int(sample_config["samples"]),)
        or states_all.shape != (int(sample_config["samples"]), 4, 16)
    ):
        raise ValueError("frozen sample arrays do not align")
    pairs = match_horizon_pairs(rows, HORIZON_FRAMES)
    if len(pairs) != 7600:
        raise ValueError("4-second pair support differs from the pinned audit")
    source = np.asarray([left for left, _ in pairs], dtype=np.int64)
    target = np.asarray([right for _, right in pairs], dtype=np.int64)
    source_global = index[source]
    target_global = index[target]
    video = unique_video[video_ids[source_global]]
    state = states_all[source_global]
    text_features = text[text_ids[source_global]]
    target_video = unique_video[video_ids[target_global, -1]]
    paired_rows = [rows[i] for i in source]
    if not all(np.isfinite(x).all() for x in (video, state, text_features, target_video)):
        raise ValueError("paired TRAIN features contain non-finite values")
    return {
        "rows": paired_rows,
        "video": video,
        "state": state,
        "text": text_features,
        "target": target_video,
        "support_audit": support,
        "sample_config_sha256": sha256_file(samples_dir / "config.json"),
        "sample_records_sha256": sha256_file(samples_dir / "records.jsonl"),
        "feature_cache_sha256": sha256_file(features_dir / "frozen-features.npz"),
        "feature_records_sha256": sha256_file(feature_records),
        "target_array_sha256": sha256_file(samples_dir / "targets-and-inputs.npz"),
    }


def _predict(torch, model, inputs, indices, device, batch_size=BATCH_SIZE):
    model.eval()
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(indices), batch_size):
            batch = torch.as_tensor(indices[start : start + batch_size], device=device)
            chunks.append(model(*(tensor[batch] for tensor in inputs)).float().cpu().numpy())
    return np.concatenate(chunks)


def _task_metrics(errors: np.ndarray, rows: list[dict[str, Any]], mask: np.ndarray | None = None):
    selected_rows = (
        rows
        if mask is None
        else [row for row, keep in zip(rows, mask, strict=True) if keep]
    )
    selected_errors = errors if mask is None else errors[mask]
    result = {}
    task_names = sorted({str(row["task"]) for row in selected_rows})
    for task in task_names:
        selected = np.asarray([str(row["task"]) == task for row in selected_rows])
        task_errors = selected_errors[selected]
        result[task] = {
            "sample_count": len(task_errors),
            "scene_group_count": len(
                {
                    row["scene_group"]
                    for row, keep in zip(selected_rows, selected, strict=True)
                    if keep
                }
            ),
            "normalized_mse": float(np.square(task_errors).mean()),
        }
    result["macro_task_normalized_mse"] = float(
        np.mean([result[task]["normalized_mse"] for task in task_names])
    )
    result["sample_weighted_normalized_mse"] = float(np.square(selected_errors).mean())
    return result


def fit_run(
    samples_dir: Path,
    features_dir: Path,
    output_dir: Path,
    *,
    device_name: str = "cpu",
) -> dict[str, Any]:
    import torch

    if output_dir.exists():
        raise FileExistsError(output_dir)
    data = _load_train_pairs(samples_dir, features_dir)
    device = torch.device(device_name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in {":4096:8", ":16:8"}:
            raise RuntimeError(
                "deterministic CUDA requires CUBLAS_WORKSPACE_CONFIG=:4096:8 or :16:8"
            )
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        if free_bytes < 3 * 1024**3:
            raise RuntimeError("CUDA free VRAM is below the 3 GiB safety reserve")
        gpu_name = torch.cuda.get_device_name(device)
        torch.cuda.reset_peak_memory_stats(device)
    else:
        free_bytes, total_bytes, gpu_name = None, None, None
    rows = data["rows"]
    groups = [str(row["scene_group"]) for row in rows]
    outer_assignment = group_folds(rows, OUTER_FOLDS, SEED)
    if set(outer_assignment.values()) != set(range(OUTER_FOLDS)):
        raise ValueError("outer folds are incomplete")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=False, exist_ok=False)
    split_path = output_dir / "outer-fold-assignment.jsonl"
    split_path.write_text(
        "".join(
            json.dumps(
                {
                    "sample_id": row["sample_id"],
                    "scene_group": row["scene_group"],
                    "task": row["task"],
                    "outer_fold": outer_assignment[str(row["scene_group"])],
                },
                sort_keys=True,
            )
            + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )
    config = {
        "schema_version": 1,
        "source_commit": "ba5355d1b180ec5947328ea9db596e637fb0594a",
        "seed": SEED,
        "horizon_frames": HORIZON_FRAMES,
        "outer_scene_group_folds": OUTER_FOLDS,
        "inner_checkpoint_selection_folds": INNER_VALIDATION_FOLDS,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "min_delta": MIN_DELTA,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "device": str(device),
        "gpu_used": device.type == "cuda",
        "deterministic_algorithms": True,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "gpu_name": gpu_name,
        "free_vram_before_training_bytes": free_bytes,
        "total_vram_bytes": total_bytes,
        "sample_config_sha256": data["sample_config_sha256"],
        "sample_records_sha256": data["sample_records_sha256"],
        "feature_cache_sha256": data["feature_cache_sha256"],
        "feature_records_sha256": data["feature_records_sha256"],
        "target_array_sha256": data["target_array_sha256"],
        "runner_sha256": sha256_file(Path(__file__)),
        "outer_fold_assignment_sha256": sha256_file(split_path),
    }
    config_path = output_dir / "effective-config.json"
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    Model = FourSecondVideoPredictor.build(torch)
    start_utc = datetime.now(UTC).isoformat()
    start_time = time.perf_counter()

    oof = {
        arm: np.full_like(data["target"], np.nan, dtype=np.float32)
        for arm in ("video_only", "video_state_instruction")
    }
    fold_summaries = []
    model_parameter_count = None
    for outer_fold in range(OUTER_FOLDS):
        heldout_groups = {
            group for group, assigned in outer_assignment.items() if assigned == outer_fold
        }
        outer_train_rows = [row for row in rows if str(row["scene_group"]) not in heldout_groups]
        inner_assignment = group_folds(
            outer_train_rows, INNER_VALIDATION_FOLDS, SEED + outer_fold + 1
        )
        inner_fold = outer_fold % INNER_VALIDATION_FOLDS
        inner_groups = {
            group for group, assigned in inner_assignment.items() if assigned == inner_fold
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
        if not len(train_indices) or not len(validation_indices) or not len(test_indices):
            raise ValueError("a nested scene fold is empty")
        train_groups = {groups[i] for i in train_indices}
        val_groups = {groups[i] for i in validation_indices}
        test_groups = {groups[i] for i in test_indices}
        if train_groups & val_groups or train_groups & test_groups or val_groups & test_groups:
            raise ValueError("nested scene groups overlap")

        video_mean, video_std = _normalize_fit(data["video"], train_indices, (0, 1))
        state_mean, state_std = _normalize_fit(data["state"], train_indices, (0, 1))
        text_mean, text_std = _normalize_fit(data["text"], train_indices, (0,))
        target_mean, target_std = _normalize_fit(data["target"], train_indices, (0,))
        video = _normalize(data["video"], video_mean, video_std)
        state = _normalize(data["state"], state_mean, state_std)
        text_features = _normalize(data["text"], text_mean, text_std)
        target = _normalize(data["target"], target_mean, target_std)
        normalized_video_for_baselines = _normalize(data["video"], target_mean, target_std)
        baseline_persistence = normalized_video_for_baselines[:, -1]
        baseline_linear = normalized_video_for_baselines[:, -1] + 4.0 * (
            normalized_video_for_baselines[:, -1] - normalized_video_for_baselines[:, -2]
        )
        baseline_mean = np.zeros_like(target)

        fold_dir = output_dir / f"fold-{outer_fold}"
        fold_dir.mkdir()
        normalizer_path = fold_dir / "normalizers.npz"
        np.savez_compressed(
            normalizer_path,
            video_mean=video_mean,
            video_std=video_std,
            state_mean=state_mean,
            state_std=state_std,
            text_mean=text_mean,
            text_std=text_std,
            target_mean=target_mean,
            target_std=target_std,
        )

        tensors_full = tuple(
            torch.from_numpy(value).to(device) for value in (video, state, text_features)
        )
        fold_result = {
            "fold": outer_fold,
            "train_sample_count": int(len(train_indices)),
            "inner_validation_sample_count": int(len(validation_indices)),
            "test_sample_count": int(len(test_indices)),
            "train_scene_group_count": len(train_groups),
            "inner_validation_scene_group_count": len(val_groups),
            "test_scene_group_count": len(test_groups),
            "test_sample_counts_by_task": dict(
                sorted(Counter(str(rows[index]["task"]) for index in test_indices).items())
            ),
            "normalizers_sha256": sha256_file(normalizer_path),
            "arms": {},
        }
        for arm in oof:
            torch.manual_seed(SEED + outer_fold)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(SEED + outer_fold)
            random.seed(SEED + outer_fold)
            np.random.seed(SEED + outer_fold)
            model = Model().to(device)
            model_parameter_count = sum(parameter.numel() for parameter in model.parameters())
            if arm == "video_only":
                arm_state = torch.zeros_like(tensors_full[1])
                arm_text = torch.zeros_like(tensors_full[2])
                arm_inputs = (tensors_full[0], arm_state, arm_text)
            else:
                arm_inputs = tensors_full
            target_tensor = torch.from_numpy(target).to(device)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
            )
            best_loss = math.inf
            best_epoch = 0
            best_state = None
            stale = 0
            history = []
            for epoch in range(1, MAX_EPOCHS + 1):
                model.train()
                generator = torch.Generator(device="cpu").manual_seed(
                    SEED + outer_fold * 1000 + epoch
                )
                order = torch.randperm(len(train_indices), generator=generator)
                train_losses = []
                for start in range(0, len(train_indices), BATCH_SIZE):
                    batch = torch.as_tensor(
                        train_indices[order[start : start + BATCH_SIZE]], device=device
                    )
                    prediction = model(*(tensor[batch] for tensor in arm_inputs))
                    loss = torch.mean((prediction - target_tensor[batch]) ** 2)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"non-finite train loss in fold {outer_fold}")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    train_losses.append(float(loss.detach()))
                validation_prediction = _predict(
                    torch, model, arm_inputs, validation_indices, device
                )
                validation_loss = float(
                    np.mean((validation_prediction - target[validation_indices]) ** 2)
                )
                history.append(
                    {
                        "epoch": epoch,
                        "train_normalized_mse": float(np.mean(train_losses)),
                        "inner_validation_normalized_mse": validation_loss,
                    }
                )
                if validation_loss < best_loss - MIN_DELTA:
                    best_loss = validation_loss
                    best_epoch = epoch
                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    }
                    stale = 0
                else:
                    stale += 1
                if stale >= PATIENCE:
                    break
            if best_state is None:
                raise RuntimeError("no inner-validation checkpoint was selected")
            model.load_state_dict(best_state, strict=True)
            predictions = _predict(torch, model, arm_inputs, test_indices, device)
            oof[arm][test_indices] = predictions
            arm_dir = fold_dir / arm
            arm_dir.mkdir()
            checkpoint = arm_dir / "best.pt"
            torch.save(
                {
                    "state_dict": best_state,
                    "arm": arm,
                    "fold": outer_fold,
                    "best_epoch": best_epoch,
                    "parameter_count": model_parameter_count,
                    "seed": SEED + outer_fold,
                    "feature_target": "frozen DINO feature at +80 frames (4 seconds)",
                },
                checkpoint,
            )
            reloaded = Model().to(device)
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            reloaded.load_state_dict(payload["state_dict"], strict=True)
            reloaded_predictions = _predict(torch, reloaded, arm_inputs, test_indices, device)
            reload_difference = float(np.max(np.abs(reloaded_predictions - predictions)))
            if reload_difference > 1e-7:
                raise RuntimeError("checkpoint reload changed held-out predictions")
            (arm_dir / "training-history.jsonl").write_text(
                "".join(json.dumps(row, sort_keys=True) + "\n" for row in history),
                encoding="utf-8",
            )
            fold_result["arms"][arm] = {
                "best_epoch": best_epoch,
                "completed_epochs": len(history),
                "selected_inner_validation_mse": best_loss,
                "reload_max_abs_prediction_difference": reload_difference,
                "checkpoint_sha256": sha256_file(checkpoint),
            }
        fold_summaries.append(fold_result)

    if any(not np.isfinite(predictions).all() for predictions in oof.values()):
        raise RuntimeError("outer-fold predictions do not cover every paired TRAIN row")
    target = np.full_like(data["target"], np.nan, dtype=np.float32)
    # Reconstruct fold-normalized targets and baselines from the exact fold statistics.
    for fold_result in fold_summaries:
        fold = fold_result["fold"]
        heldout_groups = {
            group for group, assigned in outer_assignment.items() if assigned == fold
        }
        test_indices = np.asarray(
            [i for i, group in enumerate(groups) if group in heldout_groups], dtype=np.int64
        )
        outer_train_rows = [row for row in rows if str(row["scene_group"]) not in heldout_groups]
        inner_assignment = group_folds(
            outer_train_rows, INNER_VALIDATION_FOLDS, SEED + fold + 1
        )
        inner_groups = {
            group
            for group, assigned in inner_assignment.items()
            if assigned == fold % INNER_VALIDATION_FOLDS
        }
        train_indices = np.asarray(
            [i for i, group in enumerate(groups) if group not in heldout_groups | inner_groups],
            dtype=np.int64,
        )
        mean, std = _normalize_fit(data["target"], train_indices, (0,))
        target[test_indices] = _normalize(data["target"][test_indices], mean, std)
        input_for_baseline = _normalize(data["video"][test_indices], mean, std)
        if fold == 0:
            baseline_persistence = np.full_like(data["target"], np.nan, dtype=np.float32)
            baseline_linear = np.full_like(data["target"], np.nan, dtype=np.float32)
            baseline_mean = np.full_like(data["target"], np.nan, dtype=np.float32)
        baseline_persistence[test_indices] = input_for_baseline[:, -1]
        baseline_linear[test_indices] = input_for_baseline[:, -1] + 4.0 * (
            input_for_baseline[:, -1] - input_for_baseline[:, -2]
        )
        baseline_mean[test_indices] = 0.0
    if not all(
        np.isfinite(values).all()
        for values in (target, baseline_persistence, baseline_linear)
    ):
        raise RuntimeError("cross-fold target or baseline normalization incomplete")

    prediction_errors = {
        arm: (predictions - target) ** 2 for arm, predictions in oof.items()
    }
    baseline_errors = {
        "persistence": (baseline_persistence - target) ** 2,
        "train_mean": (baseline_mean - target) ** 2,
        "linear_extrapolation": (baseline_linear - target) ** 2,
    }
    metrics = {
        arm: _task_metrics(errors.mean(axis=1), rows)
        for arm, errors in prediction_errors.items()
    }
    metrics.update(
        {
            arm: _task_metrics(errors.mean(axis=1), rows)
            for arm, errors in baseline_errors.items()
        }
    )
    group_list = list(groups)
    uncertainty = {
        arm: scene_bootstrap_difference(
            prediction_errors[arm].mean(axis=1),
            baseline_errors["persistence"].mean(axis=1),
            group_list,
        )
        for arm in oof
    }
    uncertainty["multimodal_minus_video_only"] = scene_bootstrap_difference(
        prediction_errors["video_state_instruction"].mean(axis=1),
        prediction_errors["video_only"].mean(axis=1),
        group_list,
    )

    predictions_path = output_dir / "oof-predictions.npz"
    np.savez_compressed(
        predictions_path,
        target=target,
        video_only=oof["video_only"],
        video_state_instruction=oof["video_state_instruction"],
        persistence=baseline_persistence,
        train_mean=baseline_mean,
        linear_extrapolation=baseline_linear,
    )
    metadata = {
        "schema_version": 1,
        "status": "completed_train_only_scene_grouped_cross_validation",
        "task": "4-second future DINOv2-small feature regression on RoboCasa TRAIN groups",
        "source_commit": "ba5355d1b180ec5947328ea9db596e637fb0594a",
        "data_hashes": {
            "sample_config": data["sample_config_sha256"],
            "sample_records": data["sample_records_sha256"],
            "feature_cache": data["feature_cache_sha256"],
            "feature_records": data["feature_records_sha256"],
            "target_arrays": data["target_array_sha256"],
        },
        "support_audit_summary": {
            "train_rows": data["support_audit"]["train_sample_count"],
            "scene_groups": data["support_audit"]["train_scene_group_count"],
            "4s_pairs": data["support_audit"]["horizon_results_by_frames"]["80"]["pair_count"],
        },
        "protocol": {
            "seed": SEED,
            "horizon_frames": HORIZON_FRAMES,
            "outer_scene_group_folds": OUTER_FOLDS,
            "inner_checkpoint_selection_folds": INNER_VALIDATION_FOLDS,
            "outer_folds_used_for_selection": False,
            "normalization_fit_on_inner_train_only": True,
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "min_delta_normalized_mse": MIN_DELTA,
            "batch_size": BATCH_SIZE,
            "optimizer": "AdamW",
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "arms": ["video_only", "video_state_instruction"],
            "baselines": ["persistence", "training_mean", "linear_extrapolation"],
            "selection": "minimum inner-validation normalized feature MSE",
            "outer_evaluation": "one out-of-fold prediction per sample; no checkpoint selection",
            "bootstrap": {
                "unit": "scene_group",
                "replicates": BOOTSTRAP_REPLICATES,
                "seed": SEED,
                "interval": "paired percentile 95%",
            },
        },
        "environment": {
            "python": platform.python_version(),
            "torch": importlib.metadata.version("torch"),
            "numpy": np.__version__,
            "device": str(device),
            "gpu_used": device.type == "cuda",
            "gpu_name": gpu_name,
            "deterministic_algorithms": True,
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "free_vram_before_training_bytes": free_bytes,
            "total_vram_bytes": total_bytes,
            "peak_allocated_vram_bytes": (
                int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
            ),
            "peak_reserved_vram_bytes": (
                int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else 0
            ),
            "paid_compute_usd": 0,
        },
        "parameter_count": model_parameter_count,
        "folds": fold_summaries,
        "outer_oof_metrics": metrics,
        "paired_scene_bootstrap_difference_vs_persistence": uncertainty,
        "validation_or_sealed_audit_used": False,
        "data_npz_contains_validation_values": True,
        "validation_values_summarized_or_used_for_selection": False,
        "sealed_audit_accessed": False,
        "run_started_utc": start_utc,
        "run_completed_utc": datetime.now(UTC).isoformat(),
        "elapsed_seconds": time.perf_counter() - start_time,
        "oof_prediction_sha256": sha256_file(predictions_path),
        "outer_fold_assignment_sha256": sha256_file(split_path),
        "effective_config_sha256": sha256_file(config_path),
        "runner_sha256": sha256_file(Path(__file__)),
    }
    metadata_path = output_dir / "run-metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    result = fit_run(args.samples, args.features, args.output, device_name=args.device)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "elapsed_seconds": result["elapsed_seconds"],
                "outer_oof_metrics": result["outer_oof_metrics"],
                "paired_scene_bootstrap_difference_vs_persistence": result[
                    "paired_scene_bootstrap_difference_vs_persistence"
                ],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
