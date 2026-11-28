"""CPU-only grouped-CV probe of late fusion vs cross-attention and future-IMU loss.

This is an engineering diagnostic on source-train EgoViz timestamp-matching
labels, not a product-quality evaluation. It never loads development examples.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_selected_npy_rows(
    archive_path: Path, key: str, selected_rows: set[int]
) -> dict[int, np.ndarray]:
    """Stream an NPZ member and materialize only explicitly selected rows."""
    if not selected_rows:
        return {}
    member_name = f"{key}.npy"
    selected: dict[int, np.ndarray] = {}
    with zipfile.ZipFile(archive_path) as archive:
        with archive.open(member_name) as stream:
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(stream)
            elif version in {(2, 0), (3, 0)}:
                shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(stream)
            else:
                raise ValueError(f"unsupported NPY format version {version} in {member_name}")
            if not shape or fortran_order or dtype.hasobject:
                raise ValueError(f"unsupported row layout in {member_name}")
            if min(selected_rows) < 0 or max(selected_rows) >= shape[0]:
                raise ValueError(f"selected row index outside {member_name} bounds")
            row_shape = shape[1:]
            row_items = int(np.prod(row_shape, dtype=np.int64)) if row_shape else 1
            row_bytes = row_items * dtype.itemsize
            for row_index in range(shape[0]):
                payload = stream.read(row_bytes)
                if len(payload) != row_bytes:
                    raise ValueError(f"truncated row {row_index} in {member_name}")
                if row_index in selected_rows:
                    selected[row_index] = (
                        np.frombuffer(payload, dtype=dtype).reshape(row_shape).copy()
                    )
            if stream.read(1):
                raise ValueError(f"unexpected trailing bytes in {member_name}")
    if set(selected) != selected_rows:
        raise ValueError(f"failed to extract selected rows from {member_name}")
    return selected


def _metrics(labels: np.ndarray, logits: np.ndarray) -> dict[str, float]:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=1, keepdims=True)
    one_hot = np.eye(logits.shape[1], dtype=np.float64)[labels]
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    ece = 0.0
    for lower in np.linspace(0.0, 1.0, 16)[:-1]:
        upper = lower + 1.0 / 15
        mask = (confidence >= lower) & (confidence < upper if upper < 1 else confidence <= upper)
        if mask.any():
            ece += float(mask.mean()) * abs(
                float(correct[mask].mean()) - float(confidence[mask].mean())
            )
    return {
        "accuracy": float(correct.mean()),
        "nll": float(-np.log(np.maximum(probs[np.arange(len(labels)), labels], 1e-12)).mean()),
        "brier": float(((probs - one_hot) ** 2).sum(axis=1).mean()),
        "ece_15_bins": float(ece),
        "mean_confidence": float(confidence.mean()),
    }


def _stratified_group_splits(
    labels: np.ndarray,
    groups: np.ndarray,
    *,
    n_splits: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    unique_groups = np.unique(groups)
    if len(unique_groups) < n_splits:
        raise ValueError("fewer independent groups than requested folds")
    classes = np.unique(labels)
    rng = np.random.default_rng(seed)
    shuffled = list(rng.permutation(unique_groups))
    rows_by_group = {group: np.flatnonzero(groups == group) for group in unique_groups}
    counts_by_group = {
        group: np.bincount(
            np.searchsorted(classes, labels[rows_by_group[group]]), minlength=len(classes)
        )
        for group in unique_groups
    }
    shuffled.sort(key=lambda group: -len(rows_by_group[group]))
    target_class_counts = (
        np.bincount(np.searchsorted(classes, labels), minlength=len(classes)) / n_splits
    )
    target_rows = len(labels) / n_splits
    fold_class_counts = np.zeros((n_splits, len(classes)), dtype=np.float64)
    fold_rows = np.zeros(n_splits, dtype=np.float64)
    fold_groups: list[list[Any]] = [[] for _ in range(n_splits)]
    tie_order = rng.permutation(n_splits).tolist()
    for group in shuffled:
        group_counts = counts_by_group[group]
        group_rows = len(rows_by_group[group])
        options = []
        for fold in tie_order:
            proposed_class_counts = fold_class_counts.copy()
            proposed_rows = fold_rows.copy()
            proposed_class_counts[fold] += group_counts
            proposed_rows[fold] += group_rows
            class_error = np.square(
                (proposed_class_counts - target_class_counts) / np.maximum(target_class_counts, 1.0)
            ).sum()
            row_error = np.square((proposed_rows - target_rows) / max(target_rows, 1.0)).sum()
            options.append((class_error + row_error, fold_rows[fold], fold))
        chosen = min(options)[2]
        fold_class_counts[chosen] += group_counts
        fold_rows[chosen] += group_rows
        fold_groups[chosen].append(group)
    all_indices = np.arange(len(labels))
    splits = []
    for selected_groups in fold_groups:
        validation_mask = np.isin(groups, selected_groups)
        validation = all_indices[validation_mask]
        training = all_indices[~validation_mask]
        if not len(validation) or not len(training):
            raise ValueError("group stratification produced an empty fold")
        splits.append((training, validation))
    return splits


def _bootstrap_group_delta(
    labels: np.ndarray,
    left_logits: np.ndarray,
    right_logits: np.ndarray,
    groups: np.ndarray,
    *,
    seed: int = 17,
    replicates: int = 10_000,
) -> dict[str, Any]:
    names = np.unique(groups)
    group_rows = [np.flatnonzero(groups == name) for name in names]
    left = _row_metric_arrays(labels, left_logits)
    right = _row_metric_arrays(labels, right_logits)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(names), size=(replicates, len(names)))
    deltas: dict[str, list[float]] = {"accuracy": [], "nll": []}
    for draw in draws:
        multiplicity = np.bincount(draw, minlength=len(names))
        weights = np.zeros(len(labels), dtype=np.float64)
        for group_index, count in enumerate(multiplicity):
            if count:
                weights[group_rows[group_index]] = count
        denominator = weights.sum()
        for metric in deltas:
            deltas[metric].append(
                float(((right[metric] - left[metric]) * weights).sum() / denominator)
            )
    return {
        "groups": int(len(names)),
        "replicates": replicates,
        "seed": seed,
        "interval_method": "paired source-group bootstrap, percentile 95%",
        "right_minus_left": {
            key: {
                "mean": float(np.mean(values)),
                "ci95": [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))],
            }
            for key, values in deltas.items()
        },
        "power_note": "low-power: only 48 capture-session groups; participant independence unknown",
    }


def _row_metric_arrays(labels: np.ndarray, logits: np.ndarray) -> dict[str, np.ndarray]:
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    probs = np.exp(log_probs)
    return {
        "accuracy": (probs.argmax(axis=1) == labels).astype(np.float64),
        "nll": -log_probs[np.arange(len(labels)), labels],
    }


class FusionReadout(nn.Module):
    def __init__(self, *, cross_attention: bool, auxiliary_prediction: bool):
        super().__init__()
        self.cross_attention = cross_attention
        self.auxiliary_prediction = auxiliary_prediction
        width = 64
        self.video_projection = nn.Linear(768, width)
        self.sensor_projection = nn.Linear(512, width)
        if cross_attention:
            self.cross_attention_layer = nn.MultiheadAttention(
                width, num_heads=4, batch_first=True, dropout=0.0
            )
        self.decision = nn.Sequential(nn.Linear(width * 5, 96), nn.GELU(), nn.Linear(96, 1))
        if auxiliary_prediction:
            self.future_imu = nn.Sequential(nn.Linear(width, 96), nn.GELU(), nn.Linear(96, 6 * 128))

    def forward(
        self, video: torch.Tensor, candidates: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch = video.shape[0]
        visual_tokens = self.video_projection(video)
        world_state = visual_tokens.mean(dim=1)
        sensor_tokens = self.sensor_projection(candidates.reshape(batch * 4, 96, 512))
        visual_per_option = visual_tokens.repeat_interleave(4, dim=0)
        sensor_summary = sensor_tokens.mean(dim=1)
        if self.cross_attention:
            attended, _ = self.cross_attention_layer(
                sensor_tokens,
                visual_per_option,
                visual_per_option,
                need_weights=False,
            )
            candidate_state = attended.mean(dim=1)
        else:
            candidate_state = sensor_summary
        visual_summary = visual_per_option.mean(dim=1)
        interactions = torch.cat(
            [
                candidate_state,
                sensor_summary,
                visual_summary,
                (candidate_state - visual_summary).abs(),
                candidate_state * visual_summary,
            ],
            dim=-1,
        )
        logits = self.decision(interactions).reshape(batch, 4)
        prediction = self.future_imu(world_state) if self.auxiliary_prediction else None
        return logits, prediction


def _load_data(
    train_path: Path,
    imu_path: Path,
    video_path: Path,
    sensor_path: Path,
    pairs_path: Path,
) -> dict[str, Any]:
    rows = [
        json.loads(line)
        for line in train_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    pairs_doc = json.loads(pairs_path.read_text(encoding="utf-8"))
    if pairs_doc.get("source_split_used") != "train only" or pairs_doc.get(
        "development_or_evaluation_rows_loaded"
    ):
        raise ValueError("future-pair audit is not explicitly train-only")
    pair_by_id = {pair["sample_id"]: pair for pair in pairs_doc["pairs"]}
    with np.load(video_path, allow_pickle=False) as video_npz:
        video_ids = [str(sample_id) for sample_id in video_npz["sample_id"]]
    with np.load(sensor_path, allow_pickle=False) as sensor_npz:
        sensor_window_indices = sensor_npz["window_index"]
    video_by_id = {sample_id: index for index, sample_id in enumerate(video_ids)}
    if len(video_by_id) != len(video_ids):
        raise ValueError("video feature sample IDs are not unique")
    sensor_by_index = {
        int(window_index): index for index, window_index in enumerate(sensor_window_indices)
    }
    if len(sensor_by_index) != len(sensor_window_indices):
        raise ValueError("sensor feature window indices are not unique")
    imu_windows = np.load(imu_path, mmap_mode="r", allow_pickle=False)
    eligible_rows = [
        row for row in rows if row.get("split") == "train" and row["sample_id"] in pair_by_id
    ]
    video_row_indices = {video_by_id[row["sample_id"]] for row in eligible_rows}
    sensor_window_indices_used = {
        window_index for row in eligible_rows for window_index in row["candidate_window_indices"]
    }
    sensor_window_indices_used.update(
        pair_by_id[row["sample_id"]]["future_window_index"] for row in eligible_rows
    )
    sensor_row_indices = {
        sensor_by_index[window_index] for window_index in sensor_window_indices_used
    }
    # The NPZ members contain both the historical train and development cache
    # rows. Stream their bytes but construct NumPy tensors for train IDs only.
    video_features_by_row = _read_selected_npy_rows(video_path, "features", video_row_indices)
    sensor_features_by_row = _read_selected_npy_rows(sensor_path, "features", sensor_row_indices)
    selected: list[dict[str, Any]] = []
    video_features: list[np.ndarray] = []
    option_features: list[np.ndarray] = []
    future_targets: list[np.ndarray] = []
    for row in rows:
        sample_id = row["sample_id"]
        if row.get("split") != "train" or sample_id not in pair_by_id:
            continue
        feature_index = video_by_id.get(sample_id)
        if feature_index is None:
            raise ValueError(f"train-only video feature missing for {sample_id}")
        options = row["candidate_window_indices"]
        if any(index not in sensor_by_index for index in options):
            raise ValueError(f"sensor feature missing for candidate in {sample_id}")
        pair = pair_by_id[sample_id]
        if pair["group_id"] != row["group_id"]:
            raise ValueError(f"future pair group mismatch for {sample_id}")
        selected.append(row)
        video_features.append(video_features_by_row[feature_index])
        option_features.append(
            np.stack([sensor_features_by_row[sensor_by_index[index]] for index in options])
        )
        future_targets.append(
            np.asarray(imu_windows[pair["future_window_index"]], dtype=np.float32)
        )
    if len(selected) != len(pair_by_id):
        raise ValueError("pair map and train rows do not align exactly")
    return {
        "rows": selected,
        "video": np.asarray(video_features, dtype=np.float32),
        "options": np.asarray(option_features, dtype=np.float32),
        "future": np.asarray(future_targets, dtype=np.float32),
        "labels": np.asarray([row["target_option_index"] for row in selected], dtype=np.int64),
        "groups": np.asarray([row["group_id"] for row in selected]),
        "feature_rows_materialized": {
            "video_train_rows": len(video_features_by_row),
            "sensor_windows_required_by_train": len(sensor_features_by_row),
            "development_feature_rows_materialized": 0,
            "unselected_npz_rows": "streamed and discarded without NumPy tensor construction",
        },
    }


def _scale_fold(
    data: dict[str, Any], train_idx: np.ndarray, val_idx: np.ndarray
) -> tuple[Any, ...]:
    video = data["video"]
    options = data["options"]
    future = data["future"]
    video_mean = video[train_idx].mean(axis=(0, 1), keepdims=True)
    video_std = video[train_idx].std(axis=(0, 1), keepdims=True).clip(1e-5)
    sensor_train = options[train_idx].reshape(-1, 512)
    sensor_mean = sensor_train.mean(axis=0, keepdims=True)
    sensor_std = sensor_train.std(axis=0, keepdims=True).clip(1e-5)
    future_train = future[train_idx]
    future_mean = future_train.mean(axis=(0, 2), keepdims=True)
    future_std = future_train.std(axis=(0, 2), keepdims=True).clip(1e-5)
    scaled_video = ((video - video_mean) / video_std).astype(np.float32)
    scaled_options = ((options - sensor_mean) / sensor_std).astype(np.float32)
    scaled_future = (
        ((future - future_mean) / future_std).reshape(len(future), -1).astype(np.float32)
    )
    result: list[Any] = []
    for index in (train_idx, val_idx):
        result.extend(
            [
                torch.from_numpy(scaled_video[index]),
                torch.from_numpy(scaled_options[index]),
                torch.from_numpy(scaled_future[index]),
                torch.from_numpy(data["labels"][index]),
            ]
        )
    return tuple(result)


def _fit_fold_model(
    model: FusionReadout,
    train_tensors: tuple[torch.Tensor, ...],
    val_tensors: tuple[torch.Tensor, ...],
    *,
    epochs: int,
    batch_size: int,
    seed: int,
    auxiliary_weight: float,
) -> tuple[np.ndarray, dict[str, float | None]]:
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)
    model.cpu()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    train_video, train_options, train_future, train_labels = train_tensors
    val_video, val_options, val_future, val_labels = val_tensors
    count = len(train_labels)
    order_rng = np.random.default_rng(seed)
    start = time.perf_counter()
    for _epoch in range(epochs):
        order = order_rng.permutation(count)
        model.train()
        for offset in range(0, count, batch_size):
            indices = torch.from_numpy(order[offset : offset + batch_size])
            logits, future_prediction = model(train_video[indices], train_options[indices])
            decision_loss = F.cross_entropy(logits, train_labels[indices])
            loss = decision_loss
            if future_prediction is not None:
                aux_loss = F.mse_loss(future_prediction, train_future[indices])
                loss = loss + auxiliary_weight * aux_loss
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            if not torch.isfinite(grad_norm):
                raise FloatingPointError("nonfinite gradient norm")
            optimizer.step()
    model.eval()
    with torch.no_grad():
        logits, prediction = model(val_video, val_options)
        pred_np = logits.numpy()
        future_mse = (
            float(F.mse_loss(prediction, val_future).item()) if prediction is not None else None
        )
    return pred_np, {"fit_seconds": time.perf_counter() - start, "future_mse": future_mse}


def run_cv(
    data: dict[str, Any],
    *,
    folds: int = 4,
    epochs: int = 12,
    batch_size: int = 32,
    seed: int = 17,
    auxiliary_weight: float = 0.2,
    bootstrap_replicates: int = 10_000,
) -> dict[str, Any]:
    labels, groups = data["labels"], data["groups"]
    splits = _stratified_group_splits(labels, groups, n_splits=folds, seed=seed)
    assigned = np.zeros(len(labels), dtype=np.int8)
    prediction_logits = {
        "late_fusion": np.zeros((len(labels), 4), dtype=np.float64),
        "cross_attention": np.zeros((len(labels), 4), dtype=np.float64),
        "cross_attention_future_imu_aux": np.zeros((len(labels), 4), dtype=np.float64),
    }
    fold_stats = []
    for fold, (train_idx, val_idx) in enumerate(splits):
        if set(groups[train_idx]) & set(groups[val_idx]):
            raise AssertionError("group leakage in CV split")
        assigned[val_idx] += 1
        tensors = _scale_fold(data, train_idx, val_idx)
        train_tensors = tensors[:4]
        val_tensors = tensors[4:]
        specs = {
            "late_fusion": (False, False, 0.0),
            "cross_attention": (True, False, 0.0),
            "cross_attention_future_imu_aux": (True, True, auxiliary_weight),
        }
        stats: dict[str, Any] = {
            "fold": fold,
            "train_examples": int(len(train_idx)),
            "validation_examples": int(len(val_idx)),
            "train_groups": int(len(np.unique(groups[train_idx]))),
            "validation_groups": int(len(np.unique(groups[val_idx]))),
            "arms": {},
        }
        for arm, (cross, aux, aux_weight) in specs.items():
            torch.manual_seed(seed + fold * 100 + (2 if aux else int(cross)))
            model = FusionReadout(cross_attention=cross, auxiliary_prediction=aux)
            logits, arm_stats = _fit_fold_model(
                model,
                train_tensors,
                val_tensors,
                epochs=epochs,
                batch_size=batch_size,
                seed=seed + fold,
                auxiliary_weight=aux_weight,
            )
            prediction_logits[arm][val_idx] = logits
            stats["arms"][arm] = arm_stats
        fold_stats.append(stats)
    if not np.all(assigned == 1):
        raise AssertionError("each row must be evaluated exactly once")
    prediction_logits["fixed_logit_ensemble_late_plus_cross"] = (
        prediction_logits["late_fusion"] + prediction_logits["cross_attention"]
    ) / 2
    result_metrics = {name: _metrics(labels, logits) for name, logits in prediction_logits.items()}
    pairwise = {
        "cross_attention_vs_late_fusion": _bootstrap_group_delta(
            labels,
            prediction_logits["late_fusion"],
            prediction_logits["cross_attention"],
            groups,
            seed=seed,
            replicates=bootstrap_replicates,
        ),
        "cross_attention_plus_future_imu_aux_vs_cross_attention": _bootstrap_group_delta(
            labels,
            prediction_logits["cross_attention"],
            prediction_logits["cross_attention_future_imu_aux"],
            groups,
            seed=seed,
            replicates=bootstrap_replicates,
        ),
        "fixed_logit_ensemble_vs_cross_attention": _bootstrap_group_delta(
            labels,
            prediction_logits["cross_attention"],
            prediction_logits["fixed_logit_ensemble_late_plus_cross"],
            groups,
            seed=seed,
            replicates=bootstrap_replicates,
        ),
    }
    predictions = []
    for index, row in enumerate(data["rows"]):
        predictions.append(
            {
                "sample_id": row["sample_id"],
                "group_id": row["group_id"],
                "target_option_index": int(labels[index]),
                "logits": {
                    name: logits[index].tolist() for name, logits in prediction_logits.items()
                },
            }
        )
    return {
        "task": "4-choice video-to-IMU timestamp correspondence",
        "data_status": "REVIEW_ONLY_ENGINEERING_DIAGNOSTIC_NOT_PRODUCT_QUALITY",
        "split": (
            "4-fold stratified group CV over 48 source-train capture sessions; "
            "no development rows loaded"
        ),
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "feature_cache_load_policy": data["feature_rows_materialized"],
        "optimizer": "AdamW(lr=0.001, weight_decay=0.0001), grad clip 1.0",
        "auxiliary_future_imu_loss": (
            "MSE on next raw 6x128 IMU window; standardized by train-fold channels only"
        ),
        "auxiliary_loss_weight": auxiliary_weight,
        "trainable_parameters": {
            "late_fusion": sum(
                p.numel()
                for p in FusionReadout(
                    cross_attention=False, auxiliary_prediction=False
                ).parameters()
            ),
            "cross_attention": sum(
                p.numel()
                for p in FusionReadout(
                    cross_attention=True, auxiliary_prediction=False
                ).parameters()
            ),
            "cross_attention_future_imu_aux": sum(
                p.numel()
                for p in FusionReadout(cross_attention=True, auxiliary_prediction=True).parameters()
            ),
        },
        "folds": fold_stats,
        "metrics": result_metrics,
        "paired_group_bootstrap": pairwise,
        "predictions": predictions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--imu-windows", required=True, type=Path)
    parser.add_argument("--video-features", required=True, type=Path)
    parser.add_argument("--sensor-features", required=True, type=Path)
    parser.add_argument("--future-pairs", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--epochs", default=12, type=int)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    data = _load_data(
        args.train,
        args.imu_windows,
        args.video_features,
        args.sensor_features,
        args.future_pairs,
    )
    started = time.perf_counter()
    result = run_cv(data, epochs=args.epochs)
    result["total_wall_seconds"] = time.perf_counter() - started
    inputs = [
        args.train,
        args.imu_windows,
        args.video_features,
        args.sensor_features,
        args.future_pairs,
    ]
    result["input_sha256"] = {path.name: _sha256(path) for path in inputs}
    result["software"] = {
        "python": os.sys.version,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda_used": False,
    }
    result["development_or_evaluation_rows_loaded"] = False
    result["sealed_audit_accessed"] = False
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(
        json.dumps(
            {"metrics": result["metrics"], "wall_seconds": result["total_wall_seconds"]}, indent=2
        )
    )


if __name__ == "__main__":
    main()
