"""Fit controlled small Decision readouts on a frozen RoboCasa feature cache."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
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
STAGE_CLASSES = (58, 59, 60, 61, 62, 63)
VARIANTS = (
    "instruction_time",
    "state_only",
    "video_only",
    "concat_stage_only",
    "cross_attention_stage_only",
    "cross_attention_multitask",
)


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--feature-metadata", type=Path, required=True)
    parser.add_argument("--stage-persistence", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=12)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ordered_id_sha256(sample_ids: list[str]) -> str:
    payload = ("\n".join(sample_ids) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _ece(probabilities: np.ndarray, labels: np.ndarray, bins: int = 15) -> float:
    confidence = probabilities.max(axis=1)
    prediction = probabilities.argmax(axis=1)
    edges = np.linspace(0.0, 1.0, bins + 1)
    result = 0.0
    for index in range(bins):
        mask = (confidence >= edges[index]) & (
            confidence < edges[index + 1] if index < bins - 1 else confidence <= 1.0
        )
        if mask.any():
            result += mask.mean() * abs(
                (prediction[mask] == labels[mask]).mean() - confidence[mask].mean()
            )
    return float(result)


def _metrics(probabilities: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    labels = labels.astype(np.int64)
    predictions = probabilities.argmax(axis=1)
    eps = np.finfo(np.float64).tiny
    nll_rows = -np.log(np.clip(probabilities[np.arange(len(labels)), labels], eps, 1.0))
    one_hot = np.eye(probabilities.shape[1], dtype=np.float64)[labels]
    brier_rows = np.square(probabilities - one_hot).sum(axis=1)
    per_class = {}
    for label in range(probabilities.shape[1]):
        selected = labels == label
        per_class[str(STAGE_CLASSES[label])] = {
            "count": int(selected.sum()),
            "accuracy": float((predictions[selected] == label).mean()) if selected.any() else None,
            "nll": float(nll_rows[selected].mean()) if selected.any() else None,
            "brier": float(brier_rows[selected].mean()) if selected.any() else None,
        }
    supported = [value for value in per_class.values() if value["count"]]
    return {
        "count": int(len(labels)),
        "accuracy": float((predictions == labels).mean()),
        "balanced_accuracy": float(
            np.mean([item["accuracy"] for item in supported if item["accuracy"] is not None])
        ),
        "nll": float(nll_rows.mean()),
        "macro_nll": float(np.mean([item["nll"] for item in supported if item["nll"] is not None])),
        "brier": float(brier_rows.mean()),
        "macro_brier": float(
            np.mean([item["brier"] for item in supported if item["brier"] is not None])
        ),
        "ece_15": _ece(probabilities, labels),
        "per_class": per_class,
    }


class TemporalDecisionNet(nn.Module):
    def __init__(self, mode: str, *, multitask: bool = False, task_count: int = 0) -> None:
        super().__init__()
        self.mode = mode
        self.multitask = multitask
        if mode in {
            "video_only",
            "concat_stage_only",
            "cross_attention_stage_only",
            "cross_attention_multitask",
        }:
            self.video_projection = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 64), nn.GELU())
        if mode in {
            "state_only",
            "concat_stage_only",
            "cross_attention_stage_only",
            "cross_attention_multitask",
        }:
            self.state_projection = nn.Sequential(nn.LayerNorm(16), nn.Linear(16, 64), nn.GELU())
        if mode in {"concat_stage_only"}:
            self.fusion = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.LayerNorm(64))
        if mode.startswith("cross_attention"):
            self.video_to_state = nn.MultiheadAttention(64, 4, batch_first=True)
            self.state_to_video = nn.MultiheadAttention(64, 4, batch_first=True)
            self.fusion = nn.Sequential(nn.Linear(256, 64), nn.GELU(), nn.LayerNorm(64))
        if mode != "instruction_time":
            self.recurrent = nn.LSTM(64, 64, batch_first=True)
        else:
            self.instruction_time = nn.Sequential(
                nn.Linear(task_count + 1, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU()
            )
        self.stage_head = nn.Linear(64, len(STAGE_CLASSES))
        self.gripper_head = nn.Linear(64, 2) if multitask else None

    def forward(
        self,
        video: torch.Tensor,
        state: torch.Tensor,
        task_one_hot: torch.Tensor,
        progress: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        if self.mode == "instruction_time":
            latent = self.instruction_time(torch.cat((task_one_hot, progress[:, None]), dim=1))
        else:
            if self.mode == "video_only":
                sequence = self.video_projection(video)
            elif self.mode == "state_only":
                sequence = self.state_projection(state)
            elif self.mode == "concat_stage_only":
                video_projected = self.video_projection(video)
                state_projected = self.state_projection(state)
                sequence = self.fusion(torch.cat((video_projected, state_projected), dim=-1))
            elif self.mode.startswith("cross_attention"):
                video_projected = self.video_projection(video)
                state_projected = self.state_projection(state)
                video_context, _ = self.video_to_state(
                    video_projected, state_projected, state_projected, need_weights=False
                )
                state_context, _ = self.state_to_video(
                    state_projected, video_projected, video_projected, need_weights=False
                )
                sequence = self.fusion(
                    torch.cat(
                        (video_projected, state_projected, video_context, state_context), dim=-1
                    )
                )
            else:
                raise ValueError(f"unknown model mode: {self.mode}")
            latent = self.recurrent(sequence)[0][:, -1]
        stage_logits = self.stage_head(latent)
        gripper_logits = self.gripper_head(latent) if self.gripper_head is not None else None
        return stage_logits, gripper_logits, latent


def _paired_group_bootstrap(
    labels: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    groups: np.ndarray,
    *,
    seed: int = SEED,
    replicates: int = 2000,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    group_rows = {group: np.flatnonzero(groups == group) for group in unique}
    differences = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        indexes = np.concatenate([group_rows[group] for group in sampled])
        first_accuracy = (first[indexes] == labels[indexes]).mean()
        second_accuracy = (second[indexes] == labels[indexes]).mean()
        differences[replicate] = first_accuracy - second_accuracy
    return {
        "unit": "layout_id:style_id group",
        "replicates": replicates,
        "seed": seed,
        "difference": "first candidate accuracy minus second candidate accuracy",
        "mean": float(differences.mean()),
        "percentile_95": [
            float(np.quantile(differences, 0.025)),
            float(np.quantile(differences, 0.975)),
        ],
    }


def _stage_persistence_probabilities(
    current_train: np.ndarray,
    future_train: np.ndarray,
    current_validation: np.ndarray,
    *,
    smoothing: float = 1.0,
) -> np.ndarray:
    stage_index = {stage: index for index, stage in enumerate(STAGE_CLASSES)}
    counts = np.zeros((len(STAGE_CLASSES), len(STAGE_CLASSES)), dtype=np.float64)
    for current, future in zip(current_train, future_train, strict=True):
        counts[stage_index[int(current)], stage_index[int(future)]] += 1.0
    overall = counts.sum(axis=0) + smoothing
    overall /= overall.sum()
    probabilities = np.empty((len(current_validation), len(STAGE_CLASSES)), dtype=np.float64)
    for index, current in enumerate(current_validation):
        row = counts[stage_index[int(current)]] + smoothing
        probabilities[index] = (
            row / row.sum() if counts[stage_index[int(current)]].sum() else overall
        )
    return probabilities


def _prediction_arrays(
    model: TemporalDecisionNet, data: dict[str, torch.Tensor]
) -> tuple[np.ndarray, ...]:
    model.eval()
    with torch.no_grad():
        stage, grip, _ = model(**data)
        stage_probabilities = torch.softmax(stage, dim=1).cpu().numpy()
        grip_probabilities = (
            torch.softmax(grip, dim=1).cpu().numpy() if grip is not None else np.empty((0, 2))
        )
    return stage_probabilities, grip_probabilities


def _gradient_cosine(model: TemporalDecisionNet, batch: dict[str, torch.Tensor]) -> float | None:
    if model.gripper_head is None:
        return None
    model.train()
    stage_logits, gripper_logits, latent = model(
        **{key: batch[key] for key in ("video", "state", "task_one_hot", "progress")}
    )
    stage_loss = F.cross_entropy(stage_logits, batch["stage"])
    gripper_loss = F.cross_entropy(gripper_logits, batch["gripper"])
    stage_gradient = torch.autograd.grad(stage_loss, latent, retain_graph=True)[0].reshape(-1)
    gripper_gradient = torch.autograd.grad(gripper_loss, latent)[0].reshape(-1)
    return float(F.cosine_similarity(stage_gradient, gripper_gradient, dim=0).detach())


def _load_feature_data(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as arrays:
        data = {key: arrays[key].copy() for key in arrays.files}
    for split in ("train", "validation"):
        required = (
            "video_features",
            "state_features",
            "stage_targets",
            "gripper_change_targets",
            "group_ids",
            "sample_ids",
            "task_texts",
            "query_frames",
        )
        for key in required:
            if f"{split}_{key}" not in data:
                raise ValueError(f"feature cache is missing {split}_{key}")
        sample_count = len(data[f"{split}_sample_ids"])
        if len(set(data[f"{split}_sample_ids"].tolist())) != sample_count:
            raise ValueError(f"{split} feature cache contains duplicate sample IDs")
        for key in (
            "video_features",
            "state_features",
            "stage_targets",
            "gripper_change_targets",
            "group_ids",
            "episode_ids",
            "query_frames",
            "task_texts",
            "video_sha256",
        ):
            if len(data[f"{split}_{key}"]) != sample_count:
                raise ValueError(f"{split} feature cache has misaligned {key}")
        if not np.isfinite(data[f"{split}_video_features"]).all():
            raise ValueError(f"{split} VideoPrism features contain non-finite values")
        if not np.isfinite(data[f"{split}_state_features"]).all():
            raise ValueError(f"{split} proprioception contains non-finite values")
    train_groups = set(data["train_group_ids"].tolist())
    validation_groups = set(data["validation_group_ids"].tolist())
    if train_groups & validation_groups:
        raise ValueError("feature cache has group overlap between train and validation")
    train_media = set(data["train_video_sha256"].tolist())
    validation_media = set(data["validation_video_sha256"].tolist())
    if train_media & validation_media:
        raise ValueError("feature cache has media overlap between train and validation")
    if not set(np.unique(data["train_stage_targets"])) <= set(STAGE_CLASSES):
        raise ValueError("train target includes an unregistered stage class")
    if not set(np.unique(data["validation_stage_targets"])) <= set(STAGE_CLASSES):
        raise ValueError("validation target includes an unregistered stage class")
    for split in ("train", "validation"):
        if set(np.unique(data[f"{split}_stage_targets"])) != set(STAGE_CLASSES):
            raise ValueError(f"{split} split does not support all registered stage classes")
    return data


def _normalise(train: np.ndarray, validation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = train.mean(axis=(0, 1), keepdims=True)
    std = train.std(axis=(0, 1), keepdims=True)
    std[std < 1e-6] = 1.0
    return (train - mean) / std, (validation - mean) / std


def main() -> None:
    args = _args()
    feature_path = args.features.resolve(strict=True)
    metadata_path = args.feature_metadata.resolve(strict=True)
    persistence_path = args.stage_persistence.resolve(strict=True)
    config_path = args.config.resolve(strict=True)
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite Decision output: {output}")
    if args.epochs < 1 or args.patience < 1:
        raise ValueError("epochs and patience must be positive")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    persistence = json.loads(persistence_path.read_text(encoding="utf-8"))
    if metadata.get("status") != "PASS_FROZEN_VIDEO_AND_STATE_FEATURE_EXTRACTION":
        raise ValueError("feature metadata does not report a completed frozen extraction")
    if persistence.get("status") != "PASS_STAGE_PERSISTENCE_BASELINE_DATA":
        raise ValueError("stage persistence sidecar is not a completed train/validation extraction")
    if sha256_file(feature_path) != metadata["feature_file_sha256"]:
        raise ValueError("feature cache hash differs from its metadata")
    if config["seed"] != SEED:
        raise ValueError("experiment seed differs from the frozen config")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    device = torch.device("cpu")
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU readout run must not initialize CUDA")
    arrays = _load_feature_data(feature_path)
    expected_hashes = config["source"]["split_ids_sha256"]
    for split in ("train", "validation"):
        actual_hash = ordered_id_sha256(arrays[f"{split}_sample_ids"].tolist())
        if actual_hash != expected_hashes[split]:
            raise ValueError(f"{split} sample IDs differ from the frozen pre-registration")
        if metadata["sample_id_order_sha256"].get(split) != actual_hash:
            raise ValueError(f"{split} sample order differs from extraction metadata")
        baseline_split = persistence["splits"][split]
        if ordered_id_sha256(baseline_split["sample_ids"]) != actual_hash:
            raise ValueError(f"{split} persistence labels differ from the frozen sample order")
        if baseline_split["query_frames"] != arrays[f"{split}_query_frames"].tolist():
            raise ValueError(f"{split} persistence query frames differ from feature metadata")
        if len(baseline_split["episode_lengths"]) != len(baseline_split["sample_ids"]):
            raise ValueError(f"{split} persistence episode lengths are misaligned")
        if np.any(
            arrays[f"{split}_query_frames"]
            >= np.asarray(baseline_split["episode_lengths"], dtype=np.int64)
        ):
            raise ValueError(f"{split} query frame is outside the source episode")
        if baseline_split["future_stage"] != arrays[f"{split}_stage_targets"].tolist():
            raise ValueError(f"{split} persistence future labels differ from feature targets")
        if set(baseline_split["stage_at_query"]) - set(STAGE_CLASSES):
            raise ValueError(f"{split} persistence labels include an unregistered class")
    if persistence.get("source_archive_sha256") != config["source"]["archive_sha256"]:
        raise ValueError("stage persistence source archive differs from the frozen experiment")

    train_video = arrays["train_video_features"].astype(np.float32)
    validation_video = arrays["validation_video_features"].astype(np.float32)
    train_video, validation_video = _normalise(train_video, validation_video)
    train_state = arrays["train_state_features"].astype(np.float32)
    validation_state = arrays["validation_state_features"].astype(np.float32)
    train_state, validation_state = _normalise(train_state, validation_state)
    task_texts = sorted(set(arrays["train_task_texts"].tolist()))
    text_to_id = {text: index for index, text in enumerate(task_texts)}
    if not set(arrays["validation_task_texts"].tolist()) <= set(text_to_id):
        raise ValueError("validation contains a task instruction absent from training")
    train_task_ids = np.asarray([text_to_id[x] for x in arrays["train_task_texts"].tolist()])
    validation_task_ids = np.asarray(
        [text_to_id[x] for x in arrays["validation_task_texts"].tolist()]
    )
    train_task_one_hot = np.eye(len(text_to_id), dtype=np.float32)[train_task_ids]
    validation_task_one_hot = np.eye(len(text_to_id), dtype=np.float32)[validation_task_ids]
    train_progress = arrays["train_query_frames"] / np.maximum(
        np.asarray(persistence["splits"]["train"]["episode_lengths"]) - 1, 1
    )
    validation_progress = arrays["validation_query_frames"] / np.maximum(
        np.asarray(persistence["splits"]["validation"]["episode_lengths"]) - 1, 1
    )
    stage_to_index = {stage: index for index, stage in enumerate(STAGE_CLASSES)}

    def tensor_data(split: str) -> dict[str, torch.Tensor]:
        is_train = split == "train"
        return {
            "video": torch.tensor(train_video if is_train else validation_video, device=device),
            "state": torch.tensor(train_state if is_train else validation_state, device=device),
            "task_one_hot": torch.tensor(
                train_task_one_hot if is_train else validation_task_one_hot, device=device
            ),
            "progress": torch.tensor(
                train_progress if is_train else validation_progress,
                dtype=torch.float32,
                device=device,
            ),
        }

    train_inputs = tensor_data("train")
    validation_inputs = tensor_data("validation")
    train_labels = np.asarray(
        [stage_to_index[int(value)] for value in arrays["train_stage_targets"]], dtype=np.int64
    )
    validation_labels = np.asarray(
        [stage_to_index[int(value)] for value in arrays["validation_stage_targets"]], dtype=np.int64
    )
    train_gripper = arrays["train_gripper_change_targets"].astype(np.int64)
    validation_gripper = arrays["validation_gripper_change_targets"].astype(np.int64)
    train_targets = torch.tensor(train_labels, dtype=torch.long, device=device)
    train_gripper_targets = torch.tensor(train_gripper, dtype=torch.long, device=device)
    output.mkdir(parents=True, exist_ok=False)
    history_path = output / "training-history.jsonl"
    prediction_path = output / "validation-predictions.jsonl"
    histories: list[dict[str, Any]] = []
    results: dict[str, Any] = {}
    saved_predictions: dict[str, np.ndarray] = {}
    train_group_array = arrays["train_group_ids"].astype(str)
    validation_group_array = arrays["validation_group_ids"].astype(str)
    start_time = time.perf_counter()

    for variant in VARIANTS:
        multitask = variant == "cross_attention_multitask"
        mode = variant
        torch.manual_seed(SEED)
        model = TemporalDecisionNet(mode, multitask=multitask, task_count=len(text_to_id)).to(
            device
        )
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(config["training"]["learning_rate"]),
            weight_decay=float(config["training"]["weight_decay"]),
        )
        best_score = math.inf
        best_epoch = 0
        best_state: dict[str, torch.Tensor] | None = None
        patience = 0
        epoch_history: list[dict[str, Any]] = []
        batch_size = int(config["training"]["batch_size"])
        generator = torch.Generator(device="cpu").manual_seed(SEED)

        for epoch in range(1, min(args.epochs, int(config["training"]["maximum_epochs"])) + 1):
            model.train()
            permutation = torch.randperm(len(train_labels), generator=generator)
            batch_losses = []
            for start in range(0, len(permutation), batch_size):
                indexes = permutation[start : start + batch_size]
                batch = {key: value[indexes] for key, value in train_inputs.items()}
                stage_logits, grip_logits, _ = model(**batch)
                loss = F.cross_entropy(stage_logits, train_targets[indexes])
                if grip_logits is not None:
                    loss = loss + float(
                        config["training"]["auxiliary_loss_weight"]
                    ) * F.cross_entropy(grip_logits, train_gripper_targets[indexes])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                batch_losses.append(float(loss.detach()))

            model.eval()
            with torch.no_grad():
                train_logits, _, _ = model(**train_inputs)
                validation_logits, _, _ = model(**validation_inputs)
                train_probabilities = torch.softmax(train_logits, dim=1).cpu().numpy()
                validation_probabilities = torch.softmax(validation_logits, dim=1).cpu().numpy()
                train_metrics = _metrics(train_probabilities, train_labels)
                validation_metrics = _metrics(validation_probabilities, validation_labels)
            record = {
                "variant": variant,
                "epoch": epoch,
                "train_loss_mean_batch": float(np.mean(batch_losses)),
                "train_metrics": train_metrics,
                "validation_metrics": validation_metrics,
            }
            histories.append(record)
            epoch_history.append(record)
            score = validation_metrics["macro_nll"]
            if score < best_score - float(config["training"]["early_stopping"]["min_delta"]):
                best_score = score
                best_epoch = epoch
                best_state = {
                    key: value.detach().cpu().clone() for key, value in model.state_dict().items()
                }
                patience = 0
            else:
                patience += 1
            if patience >= min(
                args.patience, int(config["training"]["early_stopping"]["patience"])
            ):
                break

        if best_state is None:
            raise RuntimeError(f"no validation-selected checkpoint for {variant}")
        model.load_state_dict(best_state)
        stage_probabilities, grip_probabilities = _prediction_arrays(model, validation_inputs)
        selected_metrics = _metrics(stage_probabilities, validation_labels)
        grip_metrics = None
        if grip_probabilities.size:
            grip_pred = grip_probabilities.argmax(axis=1)
            grip_true = validation_gripper
            eps = np.finfo(np.float64).tiny
            grip_nll = -np.log(
                np.clip(grip_probabilities[np.arange(len(grip_true)), grip_true], eps, 1.0)
            )
            grip_one_hot = np.eye(2)[grip_true]
            grip_metrics = {
                "count": int(len(grip_true)),
                "accuracy": float((grip_pred == grip_true).mean()),
                "positive_count": int(grip_true.sum()),
                "nll": float(grip_nll.mean()),
                "brier": float(np.square(grip_probabilities - grip_one_hot).sum(axis=1).mean()),
                "ece_15": _ece(grip_probabilities, grip_true),
            }
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        gradient_alignment = None
        if multitask:
            diagnostic_indexes = np.linspace(
                0, len(train_labels) - 1, min(128, len(train_labels)), dtype=np.int64
            )
            batch = {key: value[diagnostic_indexes] for key, value in train_inputs.items()}
            batch["stage"] = train_targets[diagnostic_indexes]
            batch["gripper"] = train_gripper_targets[diagnostic_indexes]
            gradient_alignment = _gradient_cosine(model, batch)
        checkpoint_path = output / f"{variant}-best.pt"
        torch.save(best_state, checkpoint_path)
        saved_predictions[variant] = stage_probabilities
        results[variant] = {
            "best_epoch": best_epoch,
            "epochs_run": len(epoch_history),
            "optimizer_updates": len(epoch_history) * math.ceil(len(train_labels) / batch_size),
            "examples_seen_with_replacement_from_epoch_shuffles": len(epoch_history)
            * len(train_labels),
            "selector": "validation macro NLL",
            "best_validation_macro_nll": best_score,
            "validation": selected_metrics,
            "auxiliary_gripper_validation": grip_metrics,
            "shared_latent_loss_gradient_cosine": gradient_alignment,
            "readout_trainable_parameters": int(parameter_count),
            "resident_parameters_including_VideoPrism": int(parameter_count + 114_365_184),
            "checkpoint": checkpoint_path.name,
        }
        print(
            json.dumps(
                {
                    "event": "candidate_complete",
                    "variant": variant,
                    "best_epoch": best_epoch,
                    "validation_accuracy": selected_metrics["accuracy"],
                    "validation_macro_nll": selected_metrics["macro_nll"],
                }
            ),
            flush=True,
        )

    class_counts = np.bincount(train_labels, minlength=len(STAGE_CLASSES))
    class_prior = class_counts / class_counts.sum()
    prior_probabilities = np.repeat(class_prior[None, :], len(validation_labels), axis=0)
    results["training_class_prior"] = {
        "best_epoch": None,
        "epochs_run": 0,
        "validation": _metrics(prior_probabilities, validation_labels),
    }
    saved_predictions["training_class_prior"] = prior_probabilities
    persistence_train = persistence["splits"]["train"]
    persistence_validation = persistence["splits"]["validation"]
    persistence_probabilities = _stage_persistence_probabilities(
        np.asarray(persistence_train["stage_at_query"], dtype=np.int64),
        np.asarray(persistence_train["future_stage"], dtype=np.int64),
        np.asarray(persistence_validation["stage_at_query"], dtype=np.int64),
        smoothing=float(config["evaluation"]["stage_persistence_baseline"]["laplace_alpha"]),
    )
    results["label_persistence_oracle_diagnostic_not_product_input"] = {
        "best_epoch": None,
        "epochs_run": 0,
        "selector": "Laplace-smoothed train transition table; diagnostic only",
        "validation": _metrics(persistence_probabilities, validation_labels),
        "uses_current_subtask_annotation": True,
        "product_input": False,
    }
    saved_predictions["label_persistence_oracle_diagnostic_not_product_input"] = (
        persistence_probabilities
    )
    bootstrap = {
        "cross_attention_stage_only_minus_video_only_accuracy": _paired_group_bootstrap(
            validation_labels,
            saved_predictions["cross_attention_stage_only"].argmax(axis=1),
            saved_predictions["video_only"].argmax(axis=1),
            validation_group_array,
        ),
        "cross_attention_stage_only_minus_state_only_accuracy": _paired_group_bootstrap(
            validation_labels,
            saved_predictions["cross_attention_stage_only"].argmax(axis=1),
            saved_predictions["state_only"].argmax(axis=1),
            validation_group_array,
        ),
        "cross_attention_multitask_minus_cross_attention_stage_only_accuracy": (
            _paired_group_bootstrap(
                validation_labels,
                saved_predictions["cross_attention_multitask"].argmax(axis=1),
                saved_predictions["cross_attention_stage_only"].argmax(axis=1),
                validation_group_array,
            )
        ),
        "cross_attention_stage_only_minus_label_persistence_diagnostic_accuracy": (
            _paired_group_bootstrap(
                validation_labels,
                saved_predictions["cross_attention_stage_only"].argmax(axis=1),
                saved_predictions["label_persistence_oracle_diagnostic_not_product_input"].argmax(
                    axis=1
                ),
                validation_group_array,
            )
        ),
    }
    with history_path.open("w", encoding="utf-8") as stream:
        for record in histories:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    with prediction_path.open("w", encoding="utf-8") as stream:
        for variant, probabilities in saved_predictions.items():
            for index, sample_id in enumerate(arrays["validation_sample_ids"].tolist()):
                row = {
                    "variant": variant,
                    "sample_id": sample_id,
                    "group_id": str(validation_group_array[index]),
                    "target_stage_id": int(STAGE_CLASSES[validation_labels[index]]),
                    "prediction_stage_id": int(STAGE_CLASSES[probabilities[index].argmax()]),
                    "probabilities_by_stage_id": {
                        str(stage): float(probabilities[index, class_index])
                        for class_index, stage in enumerate(STAGE_CLASSES)
                    },
                }
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "status": "COMPLETED_VALIDATION_SELECTED_DEVELOPMENT_READOUTS",
        "seed": SEED,
        "config_sha256": sha256_file(config_path),
        "feature_sha256": sha256_file(feature_path),
        "feature_metadata_sha256": sha256_file(metadata_path),
        "stage_persistence_sha256": sha256_file(persistence_path),
        "validation_groups": int(len(np.unique(validation_group_array))),
        "training_groups": int(len(np.unique(train_group_array))),
        "train_examples": int(len(train_labels)),
        "validation_examples": int(len(validation_labels)),
        "train_unique_video_assets": int(len(np.unique(arrays["train_video_sha256"]))),
        "validation_unique_video_assets": int(len(np.unique(arrays["validation_video_sha256"]))),
        "train_unique_episodes": int(len(np.unique(arrays["train_episode_ids"]))),
        "validation_unique_episodes": int(len(np.unique(arrays["validation_episode_ids"]))),
        "train_instruction_counts": {
            str(task): int(count)
            for task, count in zip(
                *np.unique(arrays["train_task_texts"], return_counts=True), strict=True
            )
        },
        "validation_instruction_counts": {
            str(task): int(count)
            for task, count in zip(
                *np.unique(arrays["validation_task_texts"], return_counts=True), strict=True
            )
        },
        "train_class_counts": {
            str(stage): int(class_counts[index]) for index, stage in enumerate(STAGE_CLASSES)
        },
        "validation_class_counts": {
            str(stage): int((validation_labels == index).sum())
            for index, stage in enumerate(STAGE_CLASSES)
        },
        "candidates": results,
        "paired_group_bootstrap": bootstrap,
        "bootstrap_replicates": 2000,
        "bootstrap_seed": SEED,
        "bootstrap_unit": "layout_id:style_id group",
        "device": "cpu",
        "torch": torch.__version__,
        "numpy": np.__version__,
        "python": sys.version,
        "platform": platform.platform(),
        "wall_seconds": round(time.perf_counter() - start_time, 3),
        "encoder_frozen": True,
        "sealed_or_target_split_accessed": False,
        "product_promotion": False,
    }
    (output / "run-metadata.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
