"""Fit a fixed-seed, site-grouped frozen-feature AV Decision pilot."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

SEED = 17
CLASSES = ("car", "bus", "motorbike", "truck")
EPOCHS = 100
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-3
AUXILIARY_AUDIO_WEIGHT = 0.5
AUXILIARY_VIDEO_WEIGHT = 0.5


class SharedLatentAVDecision(nn.Module):
    """Cross-modal attention, recurrent shared state, and three task outputs."""

    def __init__(self, audio_size: int = 768, video_size: int = 384, width: int = 64):
        super().__init__()
        self.audio_projection = nn.Sequential(
            nn.LayerNorm(audio_size), nn.Linear(audio_size, width)
        )
        self.video_projection = nn.Sequential(
            nn.LayerNorm(video_size), nn.Linear(video_size, width)
        )
        self.candidate_embedding = nn.Embedding(len(CLASSES), width)
        self.audio_to_video = nn.MultiheadAttention(width, 4, batch_first=True)
        self.video_to_audio = nn.MultiheadAttention(width, 4, batch_first=True)
        self.shared_input = nn.Linear(width * 4, width)
        self.shared_recurrence = nn.GRU(width, width, batch_first=True)
        self.audio_head = nn.Linear(width * 3, 1)
        self.video_head = nn.Linear(width * 3, 1)
        self.decision_head = nn.Linear(width * 2, 1)

    def shared_parameters(self) -> list[nn.Parameter]:
        modules = (
            self.candidate_embedding,
            self.audio_to_video,
            self.video_to_audio,
            self.shared_input,
            self.shared_recurrence,
        )
        return [parameter for module in modules for parameter in module.parameters()]

    def forward(self, audio: torch.Tensor, video: torch.Tensor, candidate: torch.Tensor):
        audio_tokens = self.audio_projection(audio)
        video_tokens = self.video_projection(video)
        candidate_token = self.candidate_embedding(candidate)
        audio_conditioned = audio_tokens + candidate_token[:, None, :]
        video_conditioned = video_tokens + candidate_token[:, None, :]
        audio_cross, _ = self.audio_to_video(
            audio_conditioned, video_conditioned, video_conditioned, need_weights=False
        )
        video_cross, _ = self.video_to_audio(
            video_conditioned, audio_conditioned, audio_conditioned, need_weights=False
        )
        fused = torch.cat(
            (audio_conditioned, video_conditioned, audio_cross, video_cross), dim=-1
        )
        shared, _ = self.shared_recurrence(torch.tanh(self.shared_input(fused)))
        audio_summary = audio_tokens.mean(dim=1)
        video_summary = video_tokens.mean(dim=1)
        shared_summary = shared.mean(dim=1)
        return {
            "decision": self.decision_head(
                torch.cat((shared_summary, candidate_token), dim=-1)
            ).squeeze(-1),
            "audio": self.audio_head(
                torch.cat((shared_summary, audio_summary, candidate_token), dim=-1)
            ).squeeze(-1),
            "video": self.video_head(
                torch.cat((shared_summary, video_summary, candidate_token), dim=-1)
            ).squeeze(-1),
        }


class ModalityOnlyDecision(nn.Module):
    def __init__(self, input_size: int, width: int = 64):
        super().__init__()
        self.projection = nn.Sequential(nn.LayerNorm(input_size), nn.Linear(input_size, width))
        self.candidate_embedding = nn.Embedding(len(CLASSES), width)
        self.recurrence = nn.GRU(width, width, batch_first=True)
        self.head = nn.Linear(width * 2, 1)

    def forward(self, features: torch.Tensor, candidate: torch.Tensor) -> torch.Tensor:
        candidate_token = self.candidate_embedding(candidate)
        tokens = self.projection(features) + candidate_token[:, None, :]
        shared, _ = self.recurrence(tokens)
        return self.head(
            torch.cat((shared.mean(dim=1), candidate_token), dim=-1)
        ).squeeze(-1)


def binary_metrics(
    target: np.ndarray, probability: np.ndarray, bins: int = 15
) -> dict[str, float | int]:
    target = np.asarray(target, dtype=np.int64)
    probability = np.clip(np.asarray(probability, dtype=np.float64), 1e-7, 1 - 1e-7)
    prediction = (probability >= 0.5).astype(np.int64)
    positive = target == 1
    negative = target == 0
    recall = float((prediction[positive] == 1).mean()) if positive.any() else 0.0
    specificity = float((prediction[negative] == 0).mean()) if negative.any() else 0.0
    ece = 0.0
    confidence = np.maximum(probability, 1.0 - probability)
    correct = prediction == target
    for lower in np.linspace(0.0, 1.0, bins + 1)[:-1]:
        selected = (confidence >= lower) & (confidence < lower + 1.0 / bins)
        if selected.any():
            ece += float(selected.mean()) * abs(
                float(correct[selected].mean()) - float(confidence[selected].mean())
            )
    nll = -np.mean(target * np.log(probability) + (1 - target) * np.log(1 - probability))
    return {
        "count": int(len(target)),
        "positive_count": int(positive.sum()),
        "accuracy": float((prediction == target).mean()),
        "balanced_accuracy": float((recall + specificity) / 2),
        "positive_recall": recall,
        "nll": float(nll),
        "brier": float(np.mean(np.square(probability - target))),
        "ece_15": float(ece),
        "mean_confidence": float(confidence.mean()),
    }


def _standardize(
    train: np.ndarray, values: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = train.mean(axis=(0, 1), keepdims=True)
    scale = train.std(axis=(0, 1), keepdims=True)
    scale[scale < 1e-5] = 1.0
    result = ((values - mean) / scale).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("feature standardization produced non-finite values")
    return result, mean.astype(np.float32), scale.astype(np.float32)


def task_gradient_cosines(
    model: SharedLatentAVDecision,
    tensors: dict[str, torch.Tensor],
    *,
    sample_limit: int = 64,
) -> dict[str, Any]:
    """Measure task-gradient alignment on the same fixed training minibatch."""
    sample_count = min(sample_limit, len(tensors["target"]))
    batch = {key: value[:sample_count] for key, value in tensors.items()}
    logits = model(batch["audio"], batch["video"], batch["candidate"])
    losses = {
        "decision": F.binary_cross_entropy_with_logits(logits["decision"], batch["target"]),
        "audio": F.binary_cross_entropy_with_logits(logits["audio"], batch["audio_target"]),
        "video": F.binary_cross_entropy_with_logits(logits["video"], batch["video_target"]),
    }
    parameters = model.shared_parameters()
    vectors = {}
    norms = {}
    for task, loss in losses.items():
        gradients = torch.autograd.grad(
            loss, parameters, retain_graph=True, allow_unused=True
        )
        vector = torch.cat(
            [
                gradient.detach().reshape(-1)
                if gradient is not None
                else parameter.new_zeros(parameter.numel())
                for parameter, gradient in zip(parameters, gradients, strict=True)
            ]
        )
        vectors[task] = vector
        norms[task] = float(torch.linalg.vector_norm(vector).cpu())
    cosines = {}
    task_names = tuple(losses)
    for left_index, left in enumerate(task_names):
        for right in task_names[left_index + 1 :]:
            left_vector, right_vector = vectors[left], vectors[right]
            denominator = torch.linalg.vector_norm(left_vector) * torch.linalg.vector_norm(
                right_vector
            )
            cosine = (
                torch.dot(left_vector, right_vector) / denominator
                if denominator > 0
                else torch.tensor(float("nan"), device=left_vector.device)
            )
            cosines[f"{left}_vs_{right}"] = float(cosine.cpu())
    if not all(np.isfinite(value) and value > 0 for value in norms.values()):
        raise ValueError("at least one task loss failed to reach the shared latent parameters")
    return {
        "sample_count": sample_count,
        "shared_parameter_count": sum(parameter.numel() for parameter in parameters),
        "gradient_norms": norms,
        "pairwise_cosines": cosines,
        "selection_used": False,
    }


def _train_epochs(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    sample_count: int,
    tensors: dict[str, torch.Tensor],
    *,
    variant: str,
) -> list[dict[str, float]]:
    history = []
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    model.train()
    for epoch in range(EPOCHS):
        order = torch.randperm(sample_count, generator=generator).numpy()
        total = 0.0
        for start in range(0, len(order), BATCH_SIZE):
            indices = order[start : start + BATCH_SIZE]
            index_tensor = torch.as_tensor(
                indices, dtype=torch.long, device=tensors["target"].device
            )
            batch = {key: value[index_tensor] for key, value in tensors.items()}
            optimizer.zero_grad(set_to_none=True)
            if variant in {"joint_single", "joint_aux"}:
                logits = model(batch["audio"], batch["video"], batch["candidate"])
                decision_loss = F.binary_cross_entropy_with_logits(
                    logits["decision"], batch["target"]
                )
                loss = decision_loss
                if variant == "joint_aux":
                    loss = (
                        loss
                        + AUXILIARY_AUDIO_WEIGHT
                        * F.binary_cross_entropy_with_logits(logits["audio"], batch["audio_target"])
                        + AUXILIARY_VIDEO_WEIGHT
                        * F.binary_cross_entropy_with_logits(logits["video"], batch["video_target"])
                    )
            elif variant == "audio_only":
                loss = F.binary_cross_entropy_with_logits(
                    model(batch["audio"], batch["candidate"]), batch["target"]
                )
            elif variant == "video_only":
                loss = F.binary_cross_entropy_with_logits(
                    model(batch["video"], batch["candidate"]), batch["target"]
                )
            else:
                raise ValueError(f"unknown training variant: {variant}")
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(indices)
        history.append({"epoch": epoch + 1, "train_loss": total / len(order)})
    return history


def _predict(
    model: nn.Module, variant: str, tensors: dict[str, torch.Tensor]
) -> dict[str, np.ndarray]:
    model.eval()
    with torch.inference_mode():
        if variant.startswith("joint"):
            outputs = model(tensors["audio"], tensors["video"], tensors["candidate"])
            probabilities = {
                name: 1 / (1 + np.exp(-np.clip(value.cpu().numpy(), -40, 40)))
                for name, value in outputs.items()
            }
            return {f"{name}_probability": value for name, value in probabilities.items()}
        elif variant == "audio_only":
            logits = model(tensors["audio"], tensors["candidate"]).cpu().numpy()
        else:
            logits = model(tensors["video"], tensors["candidate"]).cpu().numpy()
    return {"decision_probability": 1 / (1 + np.exp(-np.clip(logits, -40, 40)))}


def _task_target_rows(
    rows: list[dict[str, Any]], task: str
) -> list[dict[str, Any]]:
    if task not in {"audio", "video"}:
        raise ValueError(f"unknown auxiliary task: {task}")
    return [{**row, "target": int(row[f"{task}_target"])} for row in rows]


def _evaluate_predictions(
    rows: list[dict[str, Any]], probabilities: np.ndarray, condition: str
) -> dict[str, Any]:
    targets = np.asarray([int(row["target"]) for row in rows], dtype=np.int64)
    result = {"condition": condition, "overall": binary_metrics(targets, probabilities)}
    per_candidate = {}
    by_site = {}
    for candidate in CLASSES:
        indices = [i for i, row in enumerate(rows) if row["candidate"] == candidate]
        per_candidate[candidate] = binary_metrics(targets[indices], probabilities[indices])
    for site in sorted({str(row["group_id"]) for row in rows}):
        indices = [i for i, row in enumerate(rows) if row["group_id"] == site]
        by_site[site] = binary_metrics(targets[indices], probabilities[indices])
    result["per_candidate"] = per_candidate
    result["by_site"] = by_site
    result["macro_candidate_accuracy"] = float(
        np.mean([per_candidate[candidate]["accuracy"] for candidate in CLASSES])
    )
    result["macro_candidate_nll"] = float(
        np.mean([per_candidate[candidate]["nll"] for candidate in CLASSES])
    )
    return result


def validate_task_rows(rows: list[dict[str, Any]]) -> None:
    sample_ids = [str(row["sample_id"]) for row in rows]
    if not rows or len(sample_ids) != len(set(sample_ids)):
        raise ValueError("task rows must have unique sample IDs")
    by_clip: dict[str, list[dict[str, Any]]] = defaultdict(list)
    groups_by_clip: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        clip_id = str(row["clip_id"])
        candidate = str(row["candidate"])
        if candidate not in CLASSES:
            raise ValueError(f"unknown candidate class for {clip_id!r}: {candidate!r}")
        if int(row["target"]) != int(bool(row["audio_target"]) and bool(row["video_target"])):
            raise ValueError(
                "AV target is not the audio/video label conjunction: "
                f"{row['sample_id']}"
            )
        by_clip[clip_id].append(row)
        groups_by_clip[clip_id].add(str(row["group_id"]))
    for clip_id, clip_rows in by_clip.items():
        if {str(row["candidate"]) for row in clip_rows} != set(CLASSES):
            raise ValueError(f"clip does not have one decision for each candidate: {clip_id}")
        if len(clip_rows) != len(CLASSES):
            raise ValueError(f"clip has duplicate candidate decisions: {clip_id}")
        if len(groups_by_clip[clip_id]) != 1:
            raise ValueError(f"clip crosses physical-site groups: {clip_id}")


def run_pilot(
    examples_path: Path,
    features_path: Path,
    output_dir: Path,
    *,
    device: str = "cpu",
) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite output: {output_dir}")
    output_dir.mkdir(parents=True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    rows = [json.loads(line) for line in examples_path.read_text(encoding="utf-8").splitlines()]
    validate_task_rows(rows)
    with np.load(features_path, allow_pickle=False) as archive:
        clip_ids = [str(value) for value in archive["clip_ids"].tolist()]
        audio_features = archive["audio"].astype(np.float32)
        video_features = archive["video"].astype(np.float32)
    if len(clip_ids) != len(set(clip_ids)) or audio_features.shape != (len(clip_ids), 10, 768):
        raise ValueError("audio feature archive shape or clip IDs are invalid")
    if video_features.shape != (len(clip_ids), 10, 384):
        raise ValueError("video feature archive shape is invalid")
    clip_index = {clip_id: index for index, clip_id in enumerate(clip_ids)}
    example_clips = {str(row["clip_id"]) for row in rows}
    if set(clip_ids) != example_clips:
        raise ValueError("frozen features and Decision examples do not have identical clip IDs")
    if not np.isfinite(audio_features).all() or not np.isfinite(video_features).all():
        raise ValueError("frozen feature archive contains non-finite values")
    clip_groups = defaultdict(set)
    for row in rows:
        clip_groups[str(row["clip_id"])].add(str(row["group_id"]))
    if any(len(groups) != 1 for groups in clip_groups.values()):
        raise ValueError("one clip is assigned to multiple physical-site groups")

    results = []
    all_predictions = []
    unique_groups = sorted({str(row["group_id"]) for row in rows})
    if len(unique_groups) != 4:
        raise ValueError(f"expected the frozen four-site split, found {len(unique_groups)}")
    start_time = time.perf_counter()
    model_parameter_counts: dict[str, int] = {}
    for fold_index, held_out in enumerate(unique_groups):
        train_indices = np.asarray(
            [i for i, row in enumerate(rows) if str(row["group_id"]) != held_out], dtype=np.int64
        )
        test_indices = np.asarray(
            [i for i, row in enumerate(rows) if str(row["group_id"]) == held_out], dtype=np.int64
        )
        train_rows = [rows[i] for i in train_indices]
        test_rows = [rows[i] for i in test_indices]
        train_clip_indices = sorted({clip_index[str(row["clip_id"])] for row in train_rows})
        test_clip_indices = [clip_index[str(row["clip_id"])] for row in test_rows]
        train_audio, audio_mean, audio_scale = _standardize(
            audio_features[train_clip_indices], audio_features
        )
        train_video, video_mean, video_scale = _standardize(
            video_features[train_clip_indices], video_features
        )
        candidate_train = torch.tensor([CLASSES.index(row["candidate"]) for row in train_rows])
        candidate_test = torch.tensor([CLASSES.index(row["candidate"]) for row in test_rows])
        train_tensors = {
            "audio": torch.from_numpy(
                train_audio[[clip_index[row["clip_id"]] for row in train_rows]]
            ),
            "video": torch.from_numpy(
                train_video[[clip_index[row["clip_id"]] for row in train_rows]]
            ),
            "candidate": candidate_train,
            "target": torch.tensor([row["target"] for row in train_rows], dtype=torch.float32),
            "audio_target": torch.tensor(
                [row["audio_target"] for row in train_rows], dtype=torch.float32
            ),
            "video_target": torch.tensor(
                [row["video_target"] for row in train_rows], dtype=torch.float32
            ),
        }
        train_tensors = {key: value.to(device) for key, value in train_tensors.items()}
        test_tensors = {
            "audio": torch.from_numpy(train_audio[test_clip_indices]),
            "video": torch.from_numpy(train_video[test_clip_indices]),
            "candidate": candidate_test,
        }

        variants = ("joint_single", "joint_aux", "audio_only", "video_only")
        fold_results = []
        for variant_index, variant in enumerate(variants):
            torch.manual_seed(SEED + fold_index * 10 + variant_index)
            if variant in {"joint_single", "joint_aux"}:
                model = SharedLatentAVDecision()
            elif variant == "audio_only":
                model = ModalityOnlyDecision(768)
            else:
                model = ModalityOnlyDecision(384)
            model = model.to(device)
            trainable = sum(
                parameter.numel()
                for parameter in model.parameters()
                if parameter.requires_grad
            )
            model_parameter_counts[variant] = trainable
            gradient_diagnostic = (
                task_gradient_cosines(model, train_tensors)
                if variant == "joint_aux"
                else None
            )
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
            )
            train_started = time.perf_counter()
            history = _train_epochs(
                model,
                optimizer,
                len(train_rows),
                train_tensors,
                variant=variant,
            )
            training_seconds = time.perf_counter() - train_started
            evaluation_started = time.perf_counter()
            train_outputs = _predict(model, variant, train_tensors)
            test_tensors_device = {key: value.to(device) for key, value in test_tensors.items()}
            outputs = _predict(model, variant, test_tensors_device)
            evaluation_seconds = time.perf_counter() - evaluation_started
            train_prediction = train_outputs["decision_probability"]
            prediction = outputs["decision_probability"]
            train_metric = _evaluate_predictions(
                train_rows, train_prediction, f"{variant}_train"
            )
            metric = _evaluate_predictions(test_rows, prediction, variant)
            auxiliary_metrics = None
            train_auxiliary_metrics = None
            if variant == "joint_aux":
                auxiliary_metrics = {
                    task: _evaluate_predictions(
                        _task_target_rows(test_rows, task),
                        outputs[f"{task}_probability"],
                        f"joint_aux_{task}_head",
                    )
                    for task in ("audio", "video")
                }
                train_auxiliary_metrics = {
                    task: _evaluate_predictions(
                        _task_target_rows(train_rows, task),
                        train_outputs[f"{task}_probability"],
                        f"joint_aux_{task}_head_train",
                    )
                    for task in ("audio", "video")
                }
            fold_result = {
                "held_out_group": held_out,
                "variant": variant,
                "train_count": len(train_rows),
                "validation_count": len(test_rows),
                "train_clips": len(train_clip_indices),
                "selected_epoch": EPOCHS,
                "selection_rule": "fixed final epoch; no held-out checkpoint selection",
                "train_history": history,
                "training_seconds": training_seconds,
                "evaluation_seconds": evaluation_seconds,
                "shared_task_gradient_diagnostic": gradient_diagnostic,
                "train_metrics": train_metric,
                "train_auxiliary_metrics": train_auxiliary_metrics,
                "auxiliary_metrics": auxiliary_metrics,
                "train_validation_macro_accuracy_gap": (
                    train_metric["macro_candidate_accuracy"]
                    - metric["macro_candidate_accuracy"]
                ),
                "validation_minus_train_macro_nll": (
                    metric["macro_candidate_nll"] - train_metric["macro_candidate_nll"]
                ),
                "metrics": metric,
                "audio_normalization_mean_sha256": hashlib_sha_array(audio_mean),
                "audio_normalization_scale_sha256": hashlib_sha_array(audio_scale),
                "video_normalization_mean_sha256": hashlib_sha_array(video_mean),
                "video_normalization_scale_sha256": hashlib_sha_array(video_scale),
            }
            fold_results.append(fold_result)
            for row_index, row in enumerate(test_rows):
                prediction_record = {
                    "sample_id": row["sample_id"],
                    "clip_id": row["clip_id"],
                    "group_id": row["group_id"],
                    "candidate": row["candidate"],
                    "target": int(row["target"]),
                    "condition": variant,
                    "probability_yes": float(prediction[row_index]),
                    "prediction": int(prediction[row_index] >= 0.5),
                }
                if variant == "joint_aux":
                    prediction_record.update(
                        {
                            "audio_target": int(row["audio_target"]),
                            "video_target": int(row["video_target"]),
                            "audio_probability": float(outputs["audio_probability"][row_index]),
                            "video_probability": float(outputs["video_probability"][row_index]),
                        }
                    )
                all_predictions.append(prediction_record)

            if variant.startswith("joint"):
                for modality in ("audio", "video"):
                    shuffled = dict(test_tensors_device)
                    donor_by_clip = {
                        clip_id: donor
                        for clip_id, donor in zip(
                            sorted({str(row["clip_id"]) for row in test_rows}),
                            np.random.default_rng(SEED + fold_index).permutation(
                                sorted({str(row["clip_id"]) for row in test_rows})
                            ),
                            strict=True,
                        )
                    }
                    source = audio_features if modality == "audio" else video_features
                    source_index = torch.tensor(
                        [clip_index[donor_by_clip[str(row["clip_id"])] ] for row in test_rows]
                    )
                    mean = audio_mean if modality == "audio" else video_mean
                    scale = audio_scale if modality == "audio" else video_scale
                    shuffled[modality] = torch.from_numpy(
                        ((source[source_index.numpy()] - mean) / scale).astype(np.float32)
                    ).to(device)
                    altered = _predict(model, variant, shuffled)["decision_probability"]
                    fold_results.append(
                        {
                            "held_out_group": held_out,
                            "variant": f"{variant}_shuffle_{modality}",
                            "train_count": len(train_rows),
                            "validation_count": len(test_rows),
                            "metrics": _evaluate_predictions(
                                test_rows, altered, f"{variant}_shuffle_{modality}"
                            ),
                            "intervention": (
                                "modality features randomly reassigned across held-out "
                                "clips, candidate fixed"
                            ),
                        }
                    )
                    all_predictions.extend(
                        {
                            "sample_id": row["sample_id"],
                            "clip_id": row["clip_id"],
                            "group_id": row["group_id"],
                            "candidate": row["candidate"],
                            "target": int(row["target"]),
                            "condition": f"{variant}_shuffle_{modality}",
                            "probability_yes": float(probability),
                            "prediction": int(probability >= 0.5),
                        }
                        for row, probability in zip(test_rows, altered, strict=True)
                    )
            del model, optimizer
        results.extend(fold_results)

    elapsed = time.perf_counter() - start_time
    all_conditions = {}
    condition_names = sorted({row["condition"] for row in all_predictions})
    for condition in condition_names:
        condition_rows = [row for row in all_predictions if row["condition"] == condition]
        all_conditions[condition] = _evaluate_predictions(
            condition_rows,
            np.asarray([row["probability_yes"] for row in condition_rows]),
            condition,
        )
    joint_aux_rows = [row for row in all_predictions if row["condition"] == "joint_aux"]
    auxiliary_output_metrics = {
        task: _evaluate_predictions(
            _task_target_rows(joint_aux_rows, task),
            np.asarray([row[f"{task}_probability"] for row in joint_aux_rows]),
            f"joint_aux_{task}_head",
        )
        for task in ("audio", "video")
    }
    prediction_path = output_dir / "predictions.jsonl"
    prediction_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in all_predictions),
        encoding="utf-8",
    )
    result = {
        "schema_version": 1,
        "status": "four_site_development_cv_only_not_blind",
        "seed": SEED,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "class_weighting": "none; unweighted BCE; imbalance assessed with per-class metrics",
        "auxiliary_audio_weight": AUXILIARY_AUDIO_WEIGHT,
        "auxiliary_video_weight": AUXILIARY_VIDEO_WEIGHT,
        "feature_archive_sha256": hashlib_sha_file(features_path),
        "example_records_sha256": hashlib_sha_file(examples_path),
        "outer_split": "frozen leave-one-physical-site-out four-fold CV",
        "checkpoint_selection": "fixed final epoch 100; no held-out selection",
        "unique_clips": len(clip_ids),
        "unique_sites": len(unique_groups),
        "total_decisions": len(rows),
        "trainable_parameters_by_variant": model_parameter_counts,
        "elapsed_seconds": elapsed,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": importlib.metadata.version("numpy"),
            "device": device,
        },
        "held_out_metrics": results,
        "all_held_out_predictions_combined": all_conditions,
        "joint_auxiliary_output_metrics": auxiliary_output_metrics,
        "prediction_sha256": hashlib_sha_file(prediction_path),
        "limitations": [
            "only four physical recording sites",
            "development labels overlap an unknown portion of original MAVD test sources",
            "coarse clip-level class presence does not establish same-vehicle correspondence",
            "frozen AST and DINOv2 features are not a product model or general "
            "multimodal quality result",
        ],
    }
    (output_dir / "summary.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


def hashlib_sha_array(values: np.ndarray) -> str:
    import hashlib

    return hashlib.sha256(np.asarray(values, dtype=np.float32).tobytes()).hexdigest()


def hashlib_sha_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    print(
        json.dumps(
            run_pilot(args.examples, args.features, args.output_dir, device=args.device),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
