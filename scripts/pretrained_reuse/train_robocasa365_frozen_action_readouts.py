"""Compare small action/world-state readouts over frozen RoboCasa features."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SEED = 17
TASK_ORDER = (
    "ChooseRipeFruit",
    "GetToastedBread",
    "MultistepSteaming",
    "PortionOnSize",
    "SizeSorting",
)
VARIANTS = (
    "state_only",
    "video_only",
    "concat_action_only",
    "cross_attention_action_only",
    "uniform_unimodal_ensemble",
    "cross_attention_action_plus_future_state",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--feature-metadata", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--cpu-threads", type=int, default=4)
    return parser.parse_args()


class ActionWorldReadout(nn.Module):
    def __init__(self, mode: str, *, auxiliary_state: bool = False) -> None:
        super().__init__()
        self.mode = mode
        self.auxiliary_state = auxiliary_state
        self.task_embedding = nn.Embedding(len(TASK_ORDER), 8)
        if mode in {"video_only", "concat", "cross_attention"}:
            self.video_projection = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 64), nn.GELU())
        if mode in {"state_only", "concat", "cross_attention"}:
            self.state_projection = nn.Sequential(nn.LayerNorm(16), nn.Linear(16, 64), nn.GELU())
        if mode == "concat":
            self.fusion = nn.Sequential(nn.Linear(64 + 64 + 8, 64), nn.GELU(), nn.LayerNorm(64))
        elif mode == "cross_attention":
            self.video_to_state = nn.MultiheadAttention(64, 4, batch_first=True)
            self.state_to_video = nn.MultiheadAttention(64, 4, batch_first=True)
            self.fusion = nn.Sequential(
                nn.Linear(256 + 8, 64), nn.GELU(), nn.LayerNorm(64)
            )
        self.recurrent = nn.LSTM(64 + 8, 64, batch_first=True)
        self.action_head = nn.Linear(64, 12)
        self.future_state_head = nn.Linear(64, 16) if auxiliary_state else None

    def forward(
        self, video: torch.Tensor, state: torch.Tensor, task_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        if self.mode == "video_only":
            sequence = self.video_projection(video)
        elif self.mode == "state_only":
            sequence = self.state_projection(state)
        elif self.mode == "concat":
            video_part = self.video_projection(video)
            state_part = self.state_projection(state)
            task = self.task_embedding(task_ids)[:, None, :].expand(-1, video.shape[1], -1)
            sequence = self.fusion(torch.cat((video_part, state_part, task), dim=-1))
        elif self.mode == "cross_attention":
            video_part = self.video_projection(video)
            state_part = self.state_projection(state)
            video_context, _ = self.video_to_state(
                video_part, state_part, state_part, need_weights=False
            )
            state_context, _ = self.state_to_video(
                state_part, video_part, video_part, need_weights=False
            )
            task = self.task_embedding(task_ids)[:, None, :].expand(-1, video.shape[1], -1)
            sequence = self.fusion(
                torch.cat((video_part, state_part, video_context, state_context, task), dim=-1)
            )
        else:
            raise ValueError(f"unsupported readout mode {self.mode}")
        task = self.task_embedding(task_ids)[:, None, :].expand(-1, sequence.shape[1], -1)
        latent = self.recurrent(torch.cat((sequence, task), dim=-1))[0][:, -1]
        action = self.action_head(latent)
        future_state = self.future_state_head(latent) if self.future_state_head else None
        return action, future_state, latent


def _standardizers(
    train: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    states = train["state_features"]
    state_mean = states.mean(axis=(0, 1))
    state_scale = states.std(axis=(0, 1))
    state_scale = np.where(state_scale > 1e-5, state_scale, 1.0).astype(np.float32)
    action_mean = np.zeros((len(TASK_ORDER), 12), dtype=np.float32)
    action_scale = np.ones((len(TASK_ORDER), 12), dtype=np.float32)
    for task_index in range(len(TASK_ORDER)):
        selected = train["task_indices"] == task_index
        if not selected.any():
            raise ValueError(f"train split has no samples for {TASK_ORDER[task_index]}")
        values = train["actions"][selected]
        action_mean[task_index] = values.mean(axis=0)
        scale = values.std(axis=0)
        action_scale[task_index] = np.where(scale > 1e-5, scale, 1.0)
    return state_mean, state_scale, action_mean, action_scale


def _normalize(data: dict[str, np.ndarray], stats: tuple[np.ndarray, ...]) -> dict[str, np.ndarray]:
    state_mean, state_scale, action_mean, action_scale = stats
    task = data["task_indices"]
    current_state = data["state_features"][:, -1]
    delta_state = data["future_states"] - current_state
    return {
        "state": ((data["state_features"] - state_mean) / state_scale).astype(np.float32),
        "action": ((data["actions"] - action_mean[task]) / action_scale[task]).astype(
            np.float32
        ),
        "future_state_delta": (delta_state / state_scale).astype(np.float32),
        "raw_action": data["actions"],
        "task_indices": task.astype(np.int64),
        "video": data["video_features"].astype(np.float32),
        "groups": data["group_ids"],
        "sample_ids": data["sample_ids"],
    }


def _tensors(data: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        key: torch.as_tensor(value, device=device)
        for key, value in data.items()
        if key not in {"groups", "sample_ids", "raw_action", "action_mean", "action_scale"}
    }


def _macro_normalized_mae(
    pred: np.ndarray, target: np.ndarray, tasks: np.ndarray
) -> dict[str, Any]:
    per_task: dict[str, float] = {}
    for index, name in enumerate(TASK_ORDER):
        selected = tasks == index
        if selected.any():
            per_task[name] = float(np.abs(pred[selected] - target[selected]).mean())
    return {"per_task": per_task, "macro_normalized_mae": float(np.mean(list(per_task.values())))}


def _predict(
    model: nn.Module, data: dict[str, torch.Tensor], batch_size: int
) -> tuple[np.ndarray, np.ndarray | None]:
    model.eval()
    action_parts = []
    state_parts = []
    with torch.no_grad():
        for start in range(0, len(data["task_indices"]), batch_size):
            stop = start + batch_size
            action, state, _latent = model(
                data["video"][start:stop],
                data["state"][start:stop],
                data["task_indices"][start:stop],
            )
            action_parts.append(action.cpu().numpy())
            if state is not None:
                state_parts.append(state.cpu().numpy())
    return np.concatenate(action_parts), np.concatenate(state_parts) if state_parts else None


def paired_group_bootstrap_delta(
    first: np.ndarray,
    second: np.ndarray,
    target: np.ndarray,
    tasks: np.ndarray,
    groups: np.ndarray,
    *,
    repetitions: int = 2000,
    seed: int = SEED,
) -> dict[str, Any]:
    """Paired scene-cluster bootstrap for macro normalized absolute error."""
    first = np.asarray(first)
    second = np.asarray(second)
    target = np.asarray(target)
    tasks = np.asarray(tasks)
    groups = np.asarray(groups)
    if not (len(first) == len(second) == len(target) == len(tasks) == len(groups)):
        raise ValueError("bootstrap arrays must have equal lengths")
    unique_groups = np.unique(groups)
    if len(unique_groups) < 2 or repetitions < 1:
        raise ValueError("bootstrap needs at least two groups and one repetition")
    group_indices = {group: index for index, group in enumerate(unique_groups)}
    sample_group_indices = np.asarray([group_indices[group] for group in groups])
    masks = [tasks == index for index in range(len(TASK_ORDER))]

    def score(errors: np.ndarray, weights: np.ndarray) -> float:
        task_scores = []
        for mask in masks:
            selected_weights = weights[mask]
            denominator = selected_weights.sum()
            if denominator:
                task_scores.append(
                    float(
                        (errors[mask] * selected_weights[:, None]).sum()
                        / (denominator * errors.shape[1])
                    )
                )
        return float(np.mean(task_scores))

    first_errors = np.abs(first - target)
    second_errors = np.abs(second - target)
    point_delta = score(first_errors, np.ones(len(groups))) - score(
        second_errors, np.ones(len(groups))
    )
    rng = np.random.default_rng(seed)
    deltas: list[float] = []
    while len(deltas) < repetitions:
        draw = rng.integers(0, len(unique_groups), size=len(unique_groups))
        counts = np.bincount(draw, minlength=len(unique_groups))
        weights = counts[sample_group_indices].astype(np.float64)
        if any(not weights[mask].sum() for mask in masks):
            continue
        deltas.append(score(first_errors, weights) - score(second_errors, weights))
    lower, upper = np.quantile(deltas, [0.025, 0.975])
    return {
        "estimand": "first model minus second model macro task-normalized MAE; lower is better",
        "point_delta": point_delta,
        "percentile_95_ci": [float(lower), float(upper)],
        "repetitions": repetitions,
        "seed": seed,
        "resampling_unit": "unique layout:style scene group, paired across model predictions",
        "unique_groups": int(len(unique_groups)),
    }


def _train_one(
    *,
    variant: str,
    train: dict[str, Any],
    validation: dict[str, Any],
    raw_train: dict[str, np.ndarray],
    epochs: int,
    patience: int,
    batch_size: int,
    output: Path,
    device: torch.device,
) -> dict[str, Any]:
    torch.manual_seed(SEED)
    mode_by_variant = {
        "state_only": "state_only",
        "video_only": "video_only",
        "concat_action_only": "concat",
    }
    mode = mode_by_variant.get(variant, "cross_attention")
    auxiliary = variant == "cross_attention_action_plus_future_state"
    model = ActionWorldReadout(mode, auxiliary_state=auxiliary).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    train_tensors = _tensors(train, device)
    validation_tensors = _tensors(validation, device)
    best_metric = float("inf")
    best_epoch = 0
    stale_epochs = 0
    history = []
    started = time.perf_counter()
    best_path = output / f"{variant}-best.pt"
    rng = np.random.default_rng(SEED)
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(train["task_indices"]))
        losses = []
        for start in range(0, len(order), batch_size):
            indices = torch.as_tensor(order[start : start + batch_size], device=device)
            action_prediction, state_prediction, _latent = model(
                train_tensors["video"][indices],
                train_tensors["state"][indices],
                train_tensors["task_indices"][indices],
            )
            action_loss = F.smooth_l1_loss(action_prediction, train_tensors["action"][indices])
            loss = action_loss
            if auxiliary:
                if state_prediction is None:
                    raise RuntimeError("auxiliary future-state head is absent")
                state_loss = F.mse_loss(
                    state_prediction, train_tensors["future_state_delta"][indices]
                )
                loss = action_loss + state_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at {variant} epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            if not torch.isfinite(grad_norm):
                raise FloatingPointError(f"non-finite gradient norm at {variant} epoch {epoch}")
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        predicted_action, predicted_state = _predict(model, validation_tensors, batch_size)
        validation_metric = _macro_normalized_mae(
            predicted_action, validation["action"], validation["task_indices"]
        )["macro_normalized_mae"]
        record = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "validation_macro_normalized_action_mae": validation_metric,
            "validation_future_state_delta_mae": (
                float(np.abs(predicted_state - validation["future_state_delta"]).mean())
                if predicted_state is not None
                else None
            ),
        }
        history.append(record)
        if validation_metric < best_metric - 1e-4:
            best_metric = validation_metric
            best_epoch = epoch
            stale_epochs = 0
            torch.save(model.state_dict(), best_path)
        else:
            stale_epochs += 1
        if stale_epochs >= patience:
            break
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    predictions, state_predictions = _predict(model, validation_tensors, batch_size)
    metric = _macro_normalized_mae(predictions, validation["action"], validation["task_indices"])
    task = validation["task_indices"]
    action_mean = np.zeros((len(TASK_ORDER), 12), dtype=np.float32)
    for index in range(len(TASK_ORDER)):
        action_mean[index] = raw_train["actions"][raw_train["task_indices"] == index].mean(axis=0)
    raw_prediction = predictions * train["action_scale"][task] + train["action_mean"][task]
    mean_baseline = action_mean[task]
    raw_mae_by_task = {
        TASK_ORDER[index]: float(
            np.abs(raw_prediction[task == index] - validation["raw_action"][task == index]).mean()
        )
        for index in range(len(TASK_ORDER))
        if np.any(task == index)
    }
    gradient_cosine: dict[str, Any] | None = None
    if auxiliary:
        diagnostic_indices: list[int] = []
        diagnostic_groups: set[str] = set()
        for task_index in range(len(TASK_ORDER)):
            task_indices = np.flatnonzero(train["task_indices"] == task_index)
            seen_task_groups: set[str] = set()
            for index in task_indices:
                group = str(train["groups"][index])
                if group in seen_task_groups:
                    continue
                seen_task_groups.add(group)
                diagnostic_indices.append(int(index))
                diagnostic_groups.add(group)
                if len(seen_task_groups) >= 10:
                    break
        diagnostic = torch.as_tensor(diagnostic_indices, device=device)
        model.eval()
        action_logits, state_logits, latent = model(
            train_tensors["video"][diagnostic],
            train_tensors["state"][diagnostic],
            train_tensors["task_indices"][diagnostic],
        )
        action_loss = F.smooth_l1_loss(
            action_logits, train_tensors["action"][diagnostic]
        )
        state_loss = F.mse_loss(
            state_logits, train_tensors["future_state_delta"][diagnostic]
        )
        action_gradient = torch.autograd.grad(action_loss, latent, retain_graph=True)[0]
        state_gradient = torch.autograd.grad(state_loss, latent)[0]
        cosine = F.cosine_similarity(
            action_gradient.reshape(1, -1), state_gradient.reshape(1, -1)
        ).item()
        gradient_cosine = {
            "action_loss_vs_future_state_loss_cosine_at_shared_latent": float(cosine),
            "diagnostic_examples": len(diagnostic_indices),
            "diagnostic_unique_task_scene_groups": len(diagnostic_groups),
            "selection": (
                "first sample in extractor order per scene group, up to ten groups per task; "
                "TRAIN only"
            ),
        }
    result = {
        "variant": variant,
        "mode": mode,
        "auxiliary_future_state_loss": auxiliary,
        "shared_latent_gradient_cosine": gradient_cosine,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "best_validation_macro_normalized_action_mae": best_metric,
        "validation_action_metrics": metric,
        "validation_raw_action_mae": float(
            np.abs(raw_prediction - validation["raw_action"]).mean()
        ),
        "validation_raw_action_mae_by_task": raw_mae_by_task,
        "mean_action_baseline": _macro_normalized_mae(
            (mean_baseline - train["action_mean"][task]) / train["action_scale"][task],
            validation["action"],
            task,
        ),
        "validation_future_state_delta_mae": (
            float(np.abs(state_predictions - validation["future_state_delta"]).mean())
            if state_predictions is not None
            else None
        ),
        "wall_seconds": round(time.perf_counter() - started, 3),
        "history": history,
        "predictions": {
            "sample_ids": validation["sample_ids"].tolist(),
            "group_ids": validation["groups"].tolist(),
            "task_indices": task.tolist(),
            "targets": validation["raw_action"].tolist(),
            "predictions": raw_prediction.tolist(),
            "normalized_targets": validation["action"].tolist(),
            "normalized_predictions": predictions.tolist(),
            "future_state_delta_predictions": (
                state_predictions.tolist() if state_predictions is not None else None
            ),
        },
        "checkpoint_sha256": sha256_file(best_path),
    }
    return result


def main() -> None:
    args = _args()
    if args.epochs < 1 or args.patience < 1 or args.batch_size < 1 or args.cpu_threads < 1:
        raise ValueError("epochs, patience, batch size, and CPU threads must be positive")
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    metadata_path = args.feature_metadata.resolve(strict=True)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("status") != "PASS_FROZEN_VIDEO_STATE_ACTION_FEATURE_EXTRACTION":
        raise ValueError("training requires the complete frozen feature extraction")
    required_metadata = {"feature_file_sha256", "unique_media", "samples_by_task"}
    if required_metadata - set(metadata):
        raise ValueError("feature metadata is missing required identity or task-count fields")
    feature_path = args.features.resolve(strict=True)
    if sha256_file(feature_path) != metadata["feature_file_sha256"]:
        raise ValueError("feature cache hash differs from its extraction metadata")
    torch.set_num_threads(args.cpu_threads)
    torch.use_deterministic_algorithms(True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cpu")
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    with np.load(feature_path, allow_pickle=False) as cache:
        raw = {
            split: {
                key[len(split) + 1 :]: cache[key].copy()
                for key in cache.files
                if key.startswith(f"{split}_")
            }
            for split in ("train", "validation")
        }
    stats = _standardizers(raw["train"])
    normalized = {split: _normalize(data, stats) for split, data in raw.items()}
    for split in normalized:
        normalized[split]["action_mean"] = stats[2]
        normalized[split]["action_scale"] = stats[3]
    # Keep raw training arrays for the train-only mean action baseline.
    results = []
    single_models: dict[str, dict[str, Any]] = {}
    for variant in VARIANTS:
        if variant == "uniform_unimodal_ensemble":
            continue
        result = _train_one(
            variant=variant,
            train=normalized["train"],
            validation=normalized["validation"],
            raw_train=raw["train"],
            epochs=args.epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            output=output,
            device=device,
        )
        single_models[variant] = result
        (output / f"{variant}-result.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
        results.append({key: value for key, value in result.items() if key != "predictions"})
    video_pred = np.asarray(single_models["video_only"]["predictions"]["normalized_predictions"])
    state_pred = np.asarray(single_models["state_only"]["predictions"]["normalized_predictions"])
    ensemble_pred = (video_pred + state_pred) / 2.0
    validation = normalized["validation"]
    ensemble = {
        "variant": "uniform_unimodal_ensemble",
        "members": ["video_only", "state_only"],
        "weighting": "fixed arithmetic mean, no validation-tuned weights",
        "validation_action_metrics": _macro_normalized_mae(
            ensemble_pred, validation["action"], validation["task_indices"]
        ),
        "predictions": ensemble_pred.tolist(),
    }
    results.append(ensemble)
    (output / "uniform_unimodal_ensemble-result.json").write_text(
        json.dumps(ensemble, indent=2) + "\n", encoding="utf-8"
    )
    prediction_by_variant = {
        name: np.asarray(result["predictions"]["normalized_predictions"])
        for name, result in single_models.items()
    }
    prediction_by_variant["uniform_unimodal_ensemble"] = ensemble_pred
    target = validation["action"]
    tasks = validation["task_indices"]
    groups = validation["groups"]
    comparison_pairs = (
        ("video_only", "state_only"),
        ("concat_action_only", "state_only"),
        ("cross_attention_action_only", "concat_action_only"),
        ("cross_attention_action_plus_future_state", "cross_attention_action_only"),
        ("uniform_unimodal_ensemble", "state_only"),
        ("uniform_unimodal_ensemble", "video_only"),
    )
    group_bootstrap = {
        f"{first} minus {second}": paired_group_bootstrap_delta(
            prediction_by_variant[first], prediction_by_variant[second], target, tasks, groups
        )
        for first, second in comparison_pairs
    }
    summary = {
        "status": "PASS_FROZEN_FEATURE_READOUT_COMPARISON",
        "seed": SEED,
        "task_order": list(TASK_ORDER),
        "feature_metadata_sha256": sha256_file(metadata_path),
        "feature_file_sha256": metadata["feature_file_sha256"],
        "feature_train_examples": int(len(raw["train"]["sample_ids"])),
        "feature_validation_examples": int(len(raw["validation"]["sample_ids"])),
        "feature_train_groups": len(set(raw["train"]["group_ids"].tolist())),
        "feature_validation_groups": len(set(raw["validation"]["group_ids"].tolist())),
        "feature_unique_media": {
            split: metadata["unique_media"][split] for split in ("train", "validation")
        },
        "samples_by_task": metadata["samples_by_task"],
        "validation_macro_normalized_action_mae_by_variant": {
            row["variant"]: row["validation_action_metrics"]["macro_normalized_mae"]
            for row in results
        },
        "paired_scene_group_bootstrap_deltas": group_bootstrap,
        "variants": results,
        "epochs_cap": args.epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "trainable_parameter_counts": {
            key: value["trainable_parameters"] for key, value in single_models.items()
        },
        "cpu_threads": args.cpu_threads,
        "gpu_used": False,
        "sealed_or_target_split_read": False,
        "pretrained_parameters_updated": False,
        "product_decision_accuracy_measured": False,
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    (output / "comparison-results.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
