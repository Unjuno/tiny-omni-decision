"""Compare Decision-only and shared-video auxiliary-loss readouts on Path A.

This runner uses only pinned Perception train and development-validation
annotations plus the frozen Path A feature cache. It never reads test/sealed data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch.nn import functional as F

from scripts.audit_perception_train_multitask_overlap import StreamingJsonObject
from scripts.extract_perception_mcqa_text_features import sha256_file
from scripts.native_gpu_gate import process_command, validate_gpu_preflight
from scripts.train_perception_mcqa_path_a import (
    BATCH_SIZE,
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    EVALUATION_INTERVAL,
    LEARNING_RATE,
    MIN_DELTA,
    SEED,
    TOTAL_UPDATES,
    WEIGHT_DECAY,
    _normalize_train_only,
    _prediction_records,
    _tensors,
    _without_prediction_arrays,
    load_inputs,
    metrics_by_reasoning,
    paired_video_group_bootstrap,
    paired_video_group_bootstrap_by_reasoning,
)
from tiny_omni_decision.mcqa_integrity import split_unique_choice_rows
from tiny_omni_decision.perception_multitask_readout import (
    SharedTemporalActionDecisionScorer,
    build_action_frame_targets,
    masked_action_cross_entropy,
    next_feature_cosine_loss,
)

SOURCE_REVISION = "3938d2f1ba3a6b502025741cea4cd73c7b3bdfaf"
TRAIN_ALL_ARCHIVE_SHA256 = "9eaa6aad3fabdf4cde4955f333cfddf3b9e6839c5abcb271afa410870f640d78"
TRAIN_ALL_JSON_SHA256 = "3abddf196dc4a1fc0c601ef96010f57506531c2975027b611af14e5d2913ab76"
VALID_ALL_ARCHIVE_SHA256 = "eeefeb43955b1850b5e521ad774fe66675baac0a2a06617bd83ffbe43aaf03d7"
TRAIN_ALL_MEMBER = "all_train.json"
VALID_ALL_MEMBER = "all_valid.json"
ACTION_BATCH_SIZE = 64
ACTION_CLASSES = 60
MIN_FREE_CUDA_BYTES = 12 * 1024**3
ACTION_VOCABULARY_POLICY = "sorted integer label_id values present in train only"
ARMS = ("decision_only", "decision_plus_action", "decision_plus_next_feature")


def _write_json_atomic(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _validate_local_gpu_gate() -> dict[str, Any]:
    active_result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        check=True,
        capture_output=True,
        text=True,
    )
    active_pids = {
        int(line.strip())
        for line in active_result.stdout.splitlines()
        if line.strip() and line.strip().casefold() != "no running processes found"
    }
    telemetry_result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    utilization, used_mib, total_mib = (
        int(value.strip()) for value in telemetry_result.stdout.splitlines()[0].split(",")
    )
    commands = {pid: process_command(pid) for pid in active_pids}
    parent_command = process_command(os.getppid())[1]
    return validate_gpu_preflight(
        os.environ,
        active_pids=active_pids,
        memory_used_mib=used_mib,
        memory_total_mib=total_mib,
        utilization_pct=utilization,
        parent_command=parent_command,
        active_process_commands=commands,
    )


def _load_action_annotations(
    archive_path: Path,
    *,
    expected_archive_sha256: str,
    member: str,
    split: str,
    expected_video_ids: set[str],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    if sha256_file(archive_path) != expected_archive_sha256:
        raise ValueError(f"pinned {split} all-task annotation archive hash mismatch")
    if split not in {"train", "validation"} or not expected_video_ids:
        raise ValueError("invalid split or empty expected video cohort")
    rows: dict[str, dict[str, Any]] = {}
    with zipfile.ZipFile(archive_path) as archive:
        if archive.namelist() != [member]:
            raise ValueError(f"unexpected {split} annotation archive members")
        info = archive.getinfo(member)
        if info.file_size < 1 or info.file_size > 600_000_000:
            raise ValueError(f"unexpected expanded {split} annotation size")
        with archive.open(member) as stream:
            reader = StreamingJsonObject(stream)
            source_record_count = 0
            for source_key, value in reader.items():
                source_record_count += 1
                if not isinstance(value, dict):
                    raise ValueError(f"{split} source row must be an object")
                metadata = value.get("metadata")
                if not isinstance(metadata, dict):
                    raise ValueError(f"{split} source row lacks metadata")
                video_id = str(metadata.get("video_id", ""))
                if video_id != source_key:
                    raise ValueError(f"{split} source key/video identity mismatch")
                expected_source_splits = {"train"} if split == "train" else {"valid", "validation"}
                observed_split = metadata.get("split")
                if observed_split not in expected_source_splits:
                    raise ValueError(f"{split} source split metadata mismatch: {video_id}")
                if video_id in expected_video_ids:
                    annotations = value.get("action_localisation", [])
                    if annotations is None:
                        annotations = []
                    if not isinstance(annotations, list):
                        raise ValueError(f"action_localisation must be a list: {video_id}")
                    rows[video_id] = {
                        "metadata": metadata,
                        "annotations": annotations,
                    }
            json_sha256 = reader.sha256.hexdigest()
            json_bytes = reader.byte_count
    if split == "train" and json_sha256 != TRAIN_ALL_JSON_SHA256:
        raise ValueError("decompressed pinned train annotations hash mismatch")
    if set(rows) != expected_video_ids:
        missing = sorted(expected_video_ids - set(rows))[:10]
        raise ValueError(f"{split} annotation archive misses feature videos: {missing}")
    return rows, {
        "archive_sha256": expected_archive_sha256,
        "member": member,
        "member_sha256": json_sha256,
        "member_bytes": json_bytes,
        "source_record_count": source_record_count,
        "matched_feature_video_count": len(rows),
    }


def _build_action_rows(
    *,
    source_rows: dict[str, dict[str, Any]],
    video_features: dict[str, np.ndarray],
    class_to_index: dict[int, int],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = []
    totals = Counter()
    class_segment_counts = Counter()
    for video_id in sorted(source_rows):
        source = source_rows[video_id]
        annotations = source["annotations"]
        frame_count = source["metadata"].get("num_frames")
        if type(frame_count) is not int or frame_count < 1:
            raise ValueError(f"invalid source frame count for {video_id}")
        targets, mask, stats = build_action_frame_targets(
            frame_count=frame_count,
            annotations=annotations,
            action_class_to_index=class_to_index,
            requested_frames=8,
        )
        totals.update(stats)
        if stats["segments_invalid"]:
            raise ValueError(f"invalid action interval geometry for {video_id}")
        if video_id not in video_features:
            raise ValueError(f"no frozen feature exists for action video {video_id}")
        for annotation in annotations:
            if type(annotation.get("label_id")) is int:
                class_segment_counts[annotation["label_id"]] += 1
        if mask.any():
            rows.append(
                {
                    "video_id": video_id,
                    "video": video_features[video_id],
                    "targets": targets.numpy(),
                    "mask": mask.numpy(),
                }
            )
    return rows, {
        **dict(totals),
        "videos_with_supervised_sampled_frames": len(rows),
        "unique_action_classes": len(class_to_index),
        "per_class_segment_counts": {
            str(class_id): int(class_segment_counts[class_id])
            for class_id in sorted(class_to_index)
        },
    }


def _action_metrics(
    logits: np.ndarray,
    targets: np.ndarray,
    mask: np.ndarray,
    video_ids: list[str],
) -> dict[str, Any]:
    values = np.asarray(logits, dtype=np.float64)
    target_values = np.asarray(targets, dtype=np.float64)
    active = np.asarray(mask, dtype=bool)
    if values.ndim != 3 or values.shape != target_values.shape or active.shape != values.shape[:2]:
        raise ValueError("action metric tensors have inconsistent shapes")
    if len(video_ids) != len(values) or not active.any():
        raise ValueError("action metrics require aligned annotated validation frames")
    if not np.isfinite(values).all() or not np.isfinite(target_values).all():
        raise ValueError("action metric inputs must be finite")
    flat_logits = values[active]
    flat_targets = target_values[active]
    counts = flat_targets.sum(axis=-1)
    if np.any(counts <= 0):
        raise ValueError("annotated action frame has no target class")
    soft_targets = flat_targets / counts[:, None]
    shifted = flat_logits - flat_logits.max(axis=-1, keepdims=True)
    probabilities = np.exp(shifted)
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    predictions = probabilities.argmax(axis=-1)
    correct = flat_targets[np.arange(len(flat_targets)), predictions] > 0
    confidence = probabilities.max(axis=-1)
    ece = 0.0
    for index in range(10):
        low, high = index / 10, (index + 1) / 10
        bin_mask = (confidence >= low) & (
            confidence <= high if index == 9 else confidence < high
        )
        if bin_mask.any():
            ece += float(bin_mask.mean()) * abs(
                float(correct[bin_mask].mean()) - float(confidence[bin_mask].mean())
            )
    per_class = {}
    for class_index in range(values.shape[-1]):
        support = flat_targets[:, class_index] > 0
        if support.any():
            per_class[str(class_index)] = {
                "positive_frame_support": int(support.sum()),
                "top1_recall": float((predictions[support] == class_index).mean()),
            }
    unique_video_ids = sorted(set(video_ids[index] for index in range(len(video_ids))))
    return {
        "metric_scope": "conditional classification at sampled frames with source action labels",
        "count_annotated_frames": int(len(flat_targets)),
        "unique_videos_with_action_labels": int(len(unique_video_ids)),
        "accuracy_any_annotated_label": float(correct.mean()),
        "nll_soft_target": float(
            -(soft_targets * np.log(np.maximum(probabilities, 1e-15))).sum(axis=-1).mean()
        ),
        "brier_soft_target": float(((probabilities - soft_targets) ** 2).sum(axis=-1).mean()),
        "ece_10_any_annotated_label": float(ece),
        "mean_confidence": float(confidence.mean()),
        "per_class": per_class,
    }


def _evaluate_decision(model, rows, device, batch_size=256):
    model.eval()
    logits = []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            videos, texts, _ = _tensors(batch, device)
            logits.append(model.score_decision(videos, texts).cpu().numpy())
    return np.concatenate(logits, axis=0)


def _evaluate_action(model, rows, device, batch_size=256):
    model.eval()
    logits = []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            videos = torch.as_tensor(
                np.stack([row["video"] for row in batch]), dtype=torch.float32, device=device
            )
            logits.append(model.predict_actions(videos).cpu().numpy())
    return np.concatenate(logits, axis=0)


def _evaluate_next_feature(model, rows, device, batch_size=256):
    model.eval()
    predictions, targets = [], []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            videos = torch.as_tensor(
                np.stack([row["video"] for row in batch]), dtype=torch.float32, device=device
            )
            predictions.append(model.predict_next_features(videos).cpu().numpy())
            targets.append(videos[:, 1:].cpu().numpy())
    predicted = np.concatenate(predictions, axis=0)
    target = np.concatenate(targets, axis=0)
    predicted_unit = predicted / np.maximum(np.linalg.norm(predicted, axis=-1, keepdims=True), 1e-8)
    target_unit = target / np.maximum(np.linalg.norm(target, axis=-1, keepdims=True), 1e-8)
    return {
        "unique_validation_videos": len(rows),
        "video_scope": "development videos with at least one train-vocabulary action label",
        "count_frame_transitions": int(predicted.shape[0] * predicted.shape[1]),
        "mean_cosine_similarity": float((predicted_unit * target_unit).sum(axis=-1).mean()),
    }


def _write_action_predictions(path: Path, rows, logits) -> None:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    probabilities = np.exp(shifted)
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    with path.open("x", encoding="utf-8") as stream:
        for row_index, row in enumerate(rows):
            for frame_index in np.flatnonzero(row["mask"]):
                stream.write(
                    json.dumps(
                        {
                            "video_id": row["video_id"],
                            "sampled_frame_index": int(frame_index),
                            "target_action_indices": np.flatnonzero(
                                row["targets"][frame_index]
                            ).tolist(),
                            "prediction": int(probabilities[row_index, frame_index].argmax()),
                            "probabilities": probabilities[row_index, frame_index].tolist(),
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )


def _save_weights(path: Path, model) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    torch.save(model.state_dict(), temporary)
    temporary.replace(path)


def _auxiliary_weight(model, decision_batch, action_batch, arm: str):
    if arm == "decision_only":
        return 0.0, {"initial_gradient_cosine": None, "initial_gradient_norm_ratio": None}
    videos, texts, targets = decision_batch
    aux_videos, aux_targets, aux_mask = action_batch
    decision_loss = F.cross_entropy(model.score_decision(videos, texts), targets)
    shared = tuple(model.temporal_encoder.parameters())
    if arm == "decision_plus_action":
        auxiliary_loss = masked_action_cross_entropy(
            model.predict_actions(aux_videos), aux_targets, aux_mask
        )
    else:
        auxiliary_loss = next_feature_cosine_loss(
            model.predict_next_features(aux_videos), aux_videos
        )
    decision_grads = torch.autograd.grad(
        decision_loss, shared, retain_graph=True, allow_unused=True
    )
    auxiliary_grads = torch.autograd.grad(
        auxiliary_loss, shared, retain_graph=True, allow_unused=True
    )
    decision_parts = [value.reshape(-1) for value in decision_grads if value is not None]
    auxiliary_parts = [value.reshape(-1) for value in auxiliary_grads if value is not None]
    if not decision_parts or not auxiliary_parts:
        raise ValueError("both objectives must reach the shared temporal encoder")
    decision_flat = torch.cat(decision_parts)
    auxiliary_flat = torch.cat(auxiliary_parts)
    decision_norm = decision_flat.norm()
    auxiliary_norm = auxiliary_flat.norm()
    if decision_norm <= 0 or auxiliary_norm <= 0:
        raise ValueError("initial task gradient norm is zero")
    cosine = torch.dot(decision_flat, auxiliary_flat) / (decision_norm * auxiliary_norm)
    weight = float((decision_norm / auxiliary_norm).detach().cpu())
    return weight, {
        "initial_gradient_cosine": float(cosine.detach().cpu()),
        "initial_gradient_norm_ratio_decision_over_auxiliary": weight,
        "weight_policy": "equalize initial shared-LSTM gradient norms on first train batches",
        "validation_used_for_weight": False,
    }


def _fit_arm(
    *,
    name: str,
    train_rows: list[dict[str, Any]],
    validation_rows: list[dict[str, Any]],
    action_train_rows: list[dict[str, Any]],
    action_validation_rows: list[dict[str, Any]],
    output: Path,
    device: torch.device,
    auxiliary_weight: float,
) -> dict[str, Any]:
    torch.manual_seed(SEED)
    model = SharedTemporalActionDecisionScorer(action_classes=ACTION_CLASSES).to(device)
    model.auxiliary_weight = auxiliary_weight
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    parameter_counts = {
        "video_projection_and_temporal_encoder": sum(
            parameter.numel()
            for module in (model.video_projection, model.temporal_encoder)
            for parameter in module.parameters()
        ),
        "text_projection_cross_attention_and_decision_scorer": sum(
            parameter.numel()
            for module in (
                model.text_projection,
                model.cross_attention,
                model.fusion_norm,
                model.decision_scorer,
            )
            for parameter in module.parameters()
        ),
        "action_head": sum(parameter.numel() for parameter in model.action_head.parameters()),
        "next_feature_head": sum(
            parameter.numel() for parameter in model.next_feature_head.parameters()
        ),
        "total_trainable": parameter_count,
    }
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    warmup_steps = int(TOTAL_UPDATES * 0.03)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (
            (step + 1) / max(1, warmup_steps)
            if step < warmup_steps
            else 0.5
            * (1 + np.cos(np.pi * (step - warmup_steps) / max(1, TOTAL_UPDATES - warmup_steps)))
        ),
    )
    train_v, train_t, train_y = _tensors(train_rows, device)
    action_v = torch.as_tensor(
        np.stack([row["video"] for row in action_train_rows]), dtype=torch.float32, device=device
    )
    action_targets = torch.as_tensor(
        np.stack([row["targets"] for row in action_train_rows]), dtype=torch.float32, device=device
    )
    action_mask = torch.as_tensor(
        np.stack([row["mask"] for row in action_train_rows]), dtype=torch.bool, device=device
    )
    validation_targets = np.asarray([row["target"] for row in validation_rows], dtype=np.int64)
    validation_reasoning = [row["reasoning_type"] for row in validation_rows]
    arm_dir = output / name
    arm_dir.mkdir()
    history_path = arm_dir / "training-history.jsonl"
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    best_score = float("inf")
    best_step = 0
    updates = 0
    epoch = 0
    action_epoch = 0
    permutation = torch.randperm(len(train_rows), generator=generator)
    action_permutation = torch.randperm(len(action_train_rows), generator=generator)
    cursor = action_cursor = 0
    rolling = []
    action_presentations = 0
    action_video_presentations: Counter[str] = Counter()
    question_row_indices_seen: set[int] = set()
    question_presentations = 0
    start = time.perf_counter()
    interval_start = start
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    while updates < TOTAL_UPDATES:
        if cursor >= len(train_rows):
            epoch += 1
            permutation = torch.randperm(len(train_rows), generator=generator)
            cursor = 0
        q_indices = permutation[cursor : cursor + BATCH_SIZE].to(device)
        cursor += len(q_indices)
        question_presentations += len(q_indices)
        question_row_indices_seen.update(q_indices.detach().cpu().tolist())
        if action_cursor >= len(action_train_rows):
            action_epoch += 1
            action_permutation = torch.randperm(len(action_train_rows), generator=generator)
            action_cursor = 0
        action_indices = action_permutation[
            action_cursor : action_cursor + min(ACTION_BATCH_SIZE, len(action_train_rows))
        ].to(device)
        action_cursor += len(action_indices)
        if not len(q_indices) or not len(action_indices):
            raise RuntimeError("a task sampler ran out of unique training examples")
        videos, texts, targets = train_v[q_indices], train_t[q_indices], train_y[q_indices]
        option_permutation = (
            torch.rand((len(q_indices), 3), generator=generator).argsort(dim=1).to(device)
        )
        row_index = torch.arange(len(q_indices), device=device)[:, None]
        texts = texts[row_index, option_permutation]
        targets = (option_permutation == targets[:, None]).long().argmax(dim=1)
        aux_videos = action_v[action_indices]
        aux_targets = action_targets[action_indices]
        aux_mask = action_mask[action_indices]
        if name != "decision_only":
            action_presentations += len(action_indices)
            for index in action_indices.detach().cpu().tolist():
                action_video_presentations[action_train_rows[index]["video_id"]] += 1

        model.train()
        optimizer.zero_grad(set_to_none=True)
        lr_used = float(optimizer.param_groups[0]["lr"])
        decision_loss = F.cross_entropy(model.score_decision(videos, texts), targets)
        auxiliary_loss = torch.zeros((), dtype=decision_loss.dtype, device=device)
        if name == "decision_plus_action":
            auxiliary_loss = masked_action_cross_entropy(
                model.predict_actions(aux_videos), aux_targets, aux_mask
            )
        elif name == "decision_plus_next_feature":
            auxiliary_loss = next_feature_cosine_loss(
                model.predict_next_features(aux_videos), aux_videos
            )
        loss = decision_loss + float(model.auxiliary_weight) * auxiliary_loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss in {name} at update {updates + 1}")
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        if not torch.isfinite(gradient_norm):
            raise FloatingPointError(f"non-finite gradient norm in {name} at update {updates + 1}")
        optimizer.step()
        scheduler.step()
        updates += 1
        rolling.append(
            {
                "decision_ce": float(decision_loss.detach().cpu()),
                "auxiliary_loss": float(auxiliary_loss.detach().cpu()),
            }
        )
        if updates % EVALUATION_INTERVAL and updates != TOTAL_UPDATES:
            continue

        training_seconds = time.perf_counter() - interval_start
        evaluation_start = time.perf_counter()
        validation_logits = _evaluate_decision(model, validation_rows, device)
        validation_by_type = metrics_by_reasoning(
            validation_logits, validation_targets, validation_reasoning
        )
        action_logits = _evaluate_action(model, action_validation_rows, device)
        action_validation = _action_metrics(
            action_logits,
            np.stack([row["targets"] for row in action_validation_rows]),
            np.stack([row["mask"] for row in action_validation_rows]),
            [row["video_id"] for row in action_validation_rows],
        )
        next_feature_validation = _evaluate_next_feature(model, action_validation_rows, device)
        validation_seconds = time.perf_counter() - evaluation_start
        selection_score = validation_by_type["macro_reasoning"]["nll"]
        improved = selection_score < best_score - MIN_DELTA
        if improved:
            best_score = selection_score
            best_step = updates
            _save_weights(arm_dir / "best.pt", model)
        history = {
            "arm": name,
            "action_head_trained": name == "decision_plus_action",
            "next_feature_head_trained": name == "decision_plus_next_feature",
            "step": updates,
            "mcqa_epoch": epoch,
            "action_video_epoch": action_epoch,
            "lr_used_last_update": lr_used,
            "lr_next_update": float(optimizer.param_groups[0]["lr"]),
            "rolling_train_loss": {
                key: float(np.mean([row[key] for row in rolling]))
                for key in ("decision_ce", "auxiliary_loss")
            },
            "rolling_train_loss_scope": "sampled batches; not fixed-example train/validation gap",
            "gradient_norm_last_update": float(gradient_norm.detach().cpu()),
            "unique_mcqa_examples_consumed": len(question_row_indices_seen),
            "mcqa_example_presentations_total": question_presentations,
            "unique_action_videos_consumed": len(action_video_presentations),
            "action_video_presentations_total": action_presentations,
            "validation_mcqa": _without_prediction_arrays(validation_by_type),
            "validation_action": action_validation,
            "validation_next_feature_prediction": next_feature_validation,
            "selector": {
                "score": float(selection_score),
                "metric": "macro mean per-reasoning-type validation MCQA NLL",
                "min_delta": MIN_DELTA,
                "best_step": best_step,
                "improved": improved,
            },
            "training_seconds_since_previous_evaluation": training_seconds,
            "validation_seconds": validation_seconds,
            "peak_vram_bytes": int(torch.cuda.max_memory_allocated(device))
            if device.type == "cuda"
            else None,
        }
        with history_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(history, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        rolling.clear()
        interval_start = time.perf_counter()

    _save_weights(arm_dir / "final.pt", model)
    model.load_state_dict(torch.load(arm_dir / "best.pt", map_location=device, weights_only=True))
    selected_logits = _evaluate_decision(model, validation_rows, device)
    selected_metrics = metrics_by_reasoning(
        selected_logits, validation_targets, validation_reasoning
    )
    selected_action_logits = _evaluate_action(model, action_validation_rows, device)
    selected_action_metrics = _action_metrics(
        selected_action_logits,
        np.stack([row["targets"] for row in action_validation_rows]),
        np.stack([row["mask"] for row in action_validation_rows]),
        [row["video_id"] for row in action_validation_rows],
    )
    decision_prediction_path = arm_dir / "validation-predictions.jsonl"
    with decision_prediction_path.open("x", encoding="utf-8") as stream:
        for record in _prediction_records(validation_rows, selected_logits):
            stream.write(json.dumps(record, sort_keys=True) + "\n")
    action_prediction_path = arm_dir / "action-validation-predictions.jsonl"
    _write_action_predictions(
        action_prediction_path, action_validation_rows, selected_action_logits
    )
    return {
        "arm_objectives": {
            "decision_cross_entropy": True,
            "action_head_trained": name == "decision_plus_action",
            "next_feature_head_trained": name == "decision_plus_next_feature",
        },
        "updates_completed": updates,
        "trainable_parameters": parameter_count,
        "trainable_parameters_by_component": parameter_counts,
        "best_step": best_step,
        "best_macro_reasoning_nll": best_score,
        "selected_validation_mcqa": _without_prediction_arrays(selected_metrics),
        "selected_validation_action": selected_action_metrics,
        "selected_validation_next_feature_prediction": _evaluate_next_feature(
            model, action_validation_rows, device
        ),
        "auxiliary_weight": float(model.auxiliary_weight),
        "action_video_presentations": action_presentations,
        "action_unique_videos_presented": len(action_video_presentations),
        "elapsed_seconds": time.perf_counter() - start,
        "peak_vram_bytes": int(torch.cuda.max_memory_allocated(device))
        if device.type == "cuda"
        else None,
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "decision_prediction_file": str(decision_prediction_path),
        "decision_prediction_file_sha256": sha256_file(decision_prediction_path),
        "action_prediction_file": str(action_prediction_path),
        "action_prediction_file_sha256": sha256_file(action_prediction_path),
        "best_checkpoint_sha256": sha256_file(arm_dir / "best.pt"),
        "final_checkpoint_sha256": sha256_file(arm_dir / "final.pt"),
        "selected_logits": selected_logits,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.total_updates != TOTAL_UPDATES or args.eval_interval != EVALUATION_INTERVAL:
        raise ValueError(
            "this preregistered comparison requires 8192 updates and 128-step evaluations"
        )
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"fresh experiment output required: {output}")
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        torch.cuda.manual_seed_all(SEED)
    device = torch.device(
        args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    gpu_gate = _validate_local_gpu_gate() if device.type == "cuda" else None
    cuda_memory = None
    if device.type == "cuda":
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        cuda_memory = {"free_bytes_before_run": free_bytes, "total_bytes": total_bytes}
        if free_bytes < MIN_FREE_CUDA_BYTES:
            raise RuntimeError(
                "refusing to start while less than 12 GiB CUDA memory is free; "
                "wait for the active GPU job to finish"
            )
    if args.class_count != ACTION_CLASSES:
        raise ValueError("the pinned Perception action vocabulary requires 60 output classes")

    input_manifests, inputs, video_feature_hashes = load_inputs(
        corpus_root=args.corpus_root,
        text_feature_root=args.text_feature_root,
        video_feature_root=args.video_feature_manifest.parent,
        video_feature_manifest_path=args.video_feature_manifest,
    )
    train_rows, excluded_train = split_unique_choice_rows(inputs["train"])
    validation_rows, excluded_validation = split_unique_choice_rows(inputs["validation"])
    filtered = {"train": train_rows, "validation": validation_rows}
    normalized = _normalize_train_only(train_rows, filtered)
    train_rows = normalized["rows"]["train"]
    validation_rows = normalized["rows"]["validation"]
    raw_video_features = {"train": {}, "validation": {}}
    for split in ("train", "validation"):
        for row in inputs[split]:
            raw_video_features[split].setdefault(row["video_id"], row["video"])
    means = normalized["means"]["video"]
    stds = normalized["stds"]["video"]
    video_features = {
        split: {
            video_id: (feature - means) / stds
            for video_id, feature in rows.items()
        }
        for split, rows in raw_video_features.items()
    }
    train_video_ids = set(video_features["train"])
    validation_video_ids = set(video_features["validation"])
    train_source, train_source_manifest = _load_action_annotations(
        args.train_all_annotations,
        expected_archive_sha256=TRAIN_ALL_ARCHIVE_SHA256,
        member=TRAIN_ALL_MEMBER,
        split="train",
        expected_video_ids=train_video_ids,
    )
    validation_source, validation_source_manifest = _load_action_annotations(
        args.validation_all_annotations,
        expected_archive_sha256=VALID_ALL_ARCHIVE_SHA256,
        member=VALID_ALL_MEMBER,
        split="validation",
        expected_video_ids=validation_video_ids,
    )
    class_ids = sorted(
        {
            annotation["label_id"]
            for row in train_source.values()
            for annotation in row["annotations"]
            if isinstance(annotation, dict) and type(annotation.get("label_id")) is int
        }
    )
    if len(class_ids) != ACTION_CLASSES:
        raise ValueError(f"expected 60 train-derived action classes, found {len(class_ids)}")
    class_to_index = {class_id: index for index, class_id in enumerate(class_ids)}
    action_train_rows, train_action_stats = _build_action_rows(
        source_rows=train_source,
        video_features=video_features["train"],
        class_to_index=class_to_index,
    )
    action_validation_rows, validation_action_stats = _build_action_rows(
        source_rows=validation_source,
        video_features=video_features["validation"],
        class_to_index=class_to_index,
    )
    if not action_train_rows or not action_validation_rows:
        raise ValueError("pinned action task needs supervised train and validation examples")
    action_train_ids = {row["video_id"] for row in action_train_rows}
    action_validation_ids = {row["video_id"] for row in action_validation_rows}
    if action_train_ids & action_validation_ids:
        raise ValueError("action training and validation video groups overlap")

    output.mkdir(parents=True)
    np.savez_compressed(
        output / "train-only-normalization.npz",
        video_mean=normalized["means"]["video"],
        video_std=normalized["stds"]["video"],
        text_mean=normalized["means"]["text"],
        text_std=normalized["stds"]["text"],
    )
    excluded = [
        {"split": "train", **row} for row in excluded_train
    ] + [{"split": "validation", **row} for row in excluded_validation]
    excluded_path = output / "excluded-nonunique-choice-rows.json"
    excluded_path.write_text(json.dumps(excluded, indent=2, sort_keys=True) + "\n")
    model = SharedTemporalActionDecisionScorer(action_classes=ACTION_CLASSES).to(device)
    weight_diagnostics = {}
    calibration_generator = torch.Generator(device="cpu").manual_seed(SEED)
    q_order = torch.randperm(len(train_rows), generator=calibration_generator)
    action_order = torch.randperm(len(action_train_rows), generator=calibration_generator)
    calibration_count = min(BATCH_SIZE, len(train_rows))
    calibration_action_count = min(ACTION_BATCH_SIZE, len(action_train_rows))
    calibration_rows = [
        train_rows[index] for index in q_order[:calibration_count].tolist()
    ]
    calibration_v, calibration_t, calibration_y = _tensors(calibration_rows, device)
    calibration_option_order = torch.rand(
        (calibration_count, 3), generator=calibration_generator
    ).argsort(dim=1).to(device)
    calibration_row_index = torch.arange(calibration_count, device=device)[:, None]
    calibration_decision = (
        calibration_v,
        calibration_t[calibration_row_index, calibration_option_order],
        (calibration_option_order == calibration_y[:, None]).long().argmax(dim=1),
    )
    calibration_action_rows = [
        action_train_rows[index]
        for index in action_order[:calibration_action_count].tolist()
    ]
    calibration_action = (
        torch.as_tensor(
            np.stack([row["video"] for row in calibration_action_rows]),
            dtype=torch.float32,
            device=device,
        ),
        torch.as_tensor(
            np.stack([row["targets"] for row in calibration_action_rows]),
            dtype=torch.float32,
            device=device,
        ),
        torch.as_tensor(
            np.stack([row["mask"] for row in calibration_action_rows]),
            dtype=torch.bool,
            device=device,
        ),
    )
    for arm in ARMS:
        weight, diagnostics = _auxiliary_weight(
            model, calibration_decision, calibration_action, arm
        )
        weight_diagnostics[arm] = {"weight": weight, **diagnostics}
    del model

    effective_config = {
        "experiment_id": "perception-shared-temporal-multitask-v1",
        "source_revision": SOURCE_REVISION,
        "source_commit": args.source_commit,
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "source_license": "CC BY 4.0 for non-software source material",
        "action_label_audit_note": (
            "source annotations are structurally audited, not independently relabeled"
        ),
        "seed": SEED,
        "device_requested": args.device,
        "device": str(device),
        "cooperative_gpu_gate": gpu_gate,
        "cuda_memory_before_run": cuda_memory,
        "minimum_free_cuda_bytes": MIN_FREE_CUDA_BYTES,
        "arms": list(ARMS),
        "arm_objectives": {
            "decision_only": ["decision_cross_entropy"],
            "decision_plus_action": ["decision_cross_entropy", "masked_action_cross_entropy"],
            "decision_plus_next_feature": ["decision_cross_entropy", "next_feature_cosine"],
        },
        "total_updates_per_arm": TOTAL_UPDATES,
        "evaluation_interval": EVALUATION_INTERVAL,
        "decision_batch_size": BATCH_SIZE,
        "action_video_batch_size": ACTION_BATCH_SIZE,
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "scheduler": "cosine over 8192 updates; 3% linear warmup",
        "early_stopping": False,
        "validation_selector": "minimum macro mean per-reasoning-type MCQA NLL; min_delta=1e-6",
        "auxiliary_weight_policy": weight_diagnostics,
        "auxiliary_task_candidate_separation": (
            "action and next-feature objectives are separate arms"
        ),
        "action_target_policy": (
            "train-derived sorted integer label vocabulary; "
            "eight endpoint-inclusive frame indices; "
            "soft categorical target for overlaps; unlabeled sampled frames are masked"
        ),
        "action_loss": "cross entropy on annotated sampled frames only",
        "next_feature_loss": "cosine loss to detached next frozen VideoPrism frame feature",
        "train_action_source": train_source_manifest,
        "validation_action_source": validation_source_manifest,
        "action_class_ids": class_ids,
        "action_train_alignment": train_action_stats,
        "action_validation_alignment": validation_action_stats,
        "corpus_manifest_sha256": sha256_file(args.corpus_root / "manifest.json"),
        "train_jsonl_sha256": input_manifests["corpus"]["records"]["train"]["sha256"],
        "validation_jsonl_sha256": input_manifests["corpus"]["records"]["validation"]["sha256"],
        "text_feature_manifest_sha256": sha256_file(
            args.text_feature_root / "feature-manifest.json"
        ),
        "video_feature_manifest_sha256": sha256_file(args.video_feature_manifest),
        "video_model_id": input_manifests["video"]["config"]["model_id"],
        "video_model_revision": input_manifests["video"]["config"]["model_revision"],
        "video_checkpoint_sha256": input_manifests["video"]["config"][
            "checkpoint_sha256"
        ],
        "video_upstream_source_commit": input_manifests["video"]["config"][
            "upstream_source_commit"
        ],
        "video_feature_tensor_hashes_sha256": hashlib.sha256(
            "\n".join(sorted(video_feature_hashes)).encode("ascii")
        ).hexdigest(),
        "train_question_count": len(train_rows),
        "validation_question_count": len(validation_rows),
        "train_unique_video_count": len(train_video_ids),
        "validation_unique_video_count": len(validation_video_ids),
        "action_train_unique_video_count": len(action_train_rows),
        "action_validation_unique_video_count": len(action_validation_rows),
        "sealed_audit_loaded": False,
        "validation_is_blind": False,
        "option_order_augmentation": "independent uniform choice permutation; target remapped",
        "shared_gradient_diagnostics": "initial train batch only; no validation data used",
    }
    config_path = output / "effective-config.json"
    config_path.write_text(json.dumps(effective_config, indent=2, sort_keys=True) + "\n")
    metadata = {
        "status": "running",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": sys.argv,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "effective_config_sha256": sha256_file(config_path),
    }
    _write_json_atomic(output / "run-metadata.json", metadata)
    results = {}
    for name in ARMS:
        results[name] = _fit_arm(
            name=name,
            train_rows=train_rows,
            validation_rows=validation_rows,
            action_train_rows=action_train_rows,
            action_validation_rows=action_validation_rows,
            output=output,
            device=device,
            auxiliary_weight=weight_diagnostics[name]["weight"],
        )
    selected_arm = min(ARMS, key=lambda name: results[name]["best_macro_reasoning_nll"])
    validation_targets = np.asarray([row["target"] for row in validation_rows], dtype=np.int64)
    validation_video_ids = [row["video_id"] for row in validation_rows]
    validation_reasoning = [row["reasoning_type"] for row in validation_rows]
    reference_logits = results["decision_only"]["selected_logits"]
    candidate_comparisons = {}
    for candidate in ("decision_plus_action", "decision_plus_next_feature"):
        candidate_logits = results[candidate]["selected_logits"]
        reference_metrics = results["decision_only"]["selected_validation_mcqa"]
        candidate_metrics = results[candidate]["selected_validation_mcqa"]
        candidate_comparisons[candidate] = {
            "accuracy_delta_vs_decision_only": (
                candidate_metrics["overall"]["accuracy"]
                - reference_metrics["overall"]["accuracy"]
            ),
            "macro_reasoning_accuracy_delta_vs_decision_only": (
                candidate_metrics["macro_reasoning"]["accuracy"]
                - reference_metrics["macro_reasoning"]["accuracy"]
            ),
            "macro_reasoning_nll_delta_vs_decision_only": (
                candidate_metrics["macro_reasoning"]["nll"]
                - reference_metrics["macro_reasoning"]["nll"]
            ),
            "paired_video_group_bootstrap_accuracy": paired_video_group_bootstrap(
                reference_logits,
                candidate_logits,
                validation_targets,
                validation_video_ids,
                repetitions=BOOTSTRAP_REPLICATES,
                seed=BOOTSTRAP_SEED,
            ),
            "paired_video_group_bootstrap_accuracy_by_reasoning": (
                paired_video_group_bootstrap_by_reasoning(
                    reference_logits,
                    candidate_logits,
                    validation_targets,
                    validation_video_ids,
                    validation_reasoning,
                    repetitions=BOOTSTRAP_REPLICATES,
                    seed=BOOTSTRAP_SEED,
                )
            ),
        }
    summary = {
        "status": "PASS_PERCEPTION_SHARED_MULTITASK_DEVELOPMENT_EVALUATION",
        "selected_arm_by_validation_only": selected_arm,
        "candidate_comparisons_vs_decision_only": candidate_comparisons,
        "effective_config": effective_config,
        "arms": {
            name: {key: value for key, value in result.items() if key != "selected_logits"}
            for name, result in results.items()
        },
        "scope_warning": (
            "single-source Perception video/text Decision and action-frame development tasks; "
            "not audio, drawing, full action localization, sealed evaluation, or product proof"
        ),
    }
    _write_json_atomic(output / "summary.json", summary)
    metadata.update(
        {
            "status": "complete",
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "summary_sha256": sha256_file(output / "summary.json"),
        }
    )
    _write_json_atomic(output / "run-metadata.json", metadata)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--text-feature-root", type=Path, required=True)
    parser.add_argument("--video-feature-manifest", type=Path, required=True)
    parser.add_argument("--train-all-annotations", type=Path, required=True)
    parser.add_argument("--validation-all-annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--total-updates", type=int, default=TOTAL_UPDATES)
    parser.add_argument("--eval-interval", type=int, default=EVALUATION_INTERVAL)
    parser.add_argument("--class-count", type=int, default=ACTION_CLASSES)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
