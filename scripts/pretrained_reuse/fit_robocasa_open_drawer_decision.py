"""Fit a frozen-feature option scorer for the preflighted OpenDrawer task."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

OPTION_IDS = ("negative_y", "neutral_y", "positive_y")
OPTION_TEXTS = (
    "Move the end effector in the robot-frame negative Y direction.",
    "Keep the end effector Y position approximately unchanged.",
    "Move the end effector in the robot-frame positive Y direction.",
)
ARMS = ("video_only", "state_only", "instruction_only", "video_state_instruction")
SEED = 17
DEADBAND = 0.05
OPTION_COUNT = len(OPTION_IDS)
VIDEO_FEATURE_SIZE = 768 * 2  # Four-frame mean and last-minus-first feature.
STATE_FEATURE_SIZE = 4 * 16
INSTRUCTION_FEATURE_SIZE = 384
OPTION_FEATURE_SIZE = 384


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def action_y_labels(actions: np.ndarray, deadband: float = DEADBAND) -> np.ndarray:
    values = np.asarray(actions, dtype=np.float64)
    if values.ndim == 2:
        if values.shape[1] != 12:
            raise ValueError("action matrix must have 12 columns")
        values = values[:, 6]
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("action Y targets must be a finite vector")
    if not math.isfinite(deadband) or deadband <= 0:
        raise ValueError("deadband must be finite and positive")
    labels = np.ones(len(values), dtype=np.int64)
    boundary_tolerance = 1e-7
    labels[values < -deadband - boundary_tolerance] = 0
    labels[values > deadband + boundary_tolerance] = 2
    return labels


def assert_scene_group_integrity(records: list[dict[str, Any]]) -> None:
    split_by_group: dict[str, set[str]] = defaultdict(set)
    sample_ids = []
    for row in records:
        split = row.get("split")
        group = row.get("scene_group")
        sample_id = row.get("sample_id")
        if split not in {"train", "validation"}:
            raise ValueError(f"unexpected sample split: {split}")
        if not isinstance(group, str) or not group:
            raise ValueError("sample is missing a scene-group identity")
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError("sample is missing an ID")
        split_by_group[group].add(split)
        sample_ids.append(sample_id)
    if any(len(splits) != 1 for splits in split_by_group.values()):
        raise ValueError("scene group crosses train and validation")
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("sample IDs are not unique")


def observation_features(
    video_features: np.ndarray,
    state_sequences: np.ndarray,
    instruction_features: np.ndarray,
    arm: str,
) -> np.ndarray:
    video = np.asarray(video_features, dtype=np.float32)
    states = np.asarray(state_sequences, dtype=np.float32)
    instructions = np.asarray(instruction_features, dtype=np.float32)
    count = len(video)
    if video.shape != (count, 4, 768):
        raise ValueError("video features must have shape [samples,4,768]")
    if states.shape != (count, 4, 16):
        raise ValueError("state sequences must have shape [samples,4,16]")
    if instructions.shape != (count, 384):
        raise ValueError("instruction features must have shape [samples,384]")
    if not all(np.isfinite(x).all() for x in (video, states, instructions)):
        raise ValueError("input features contain non-finite values")
    parts = {
        "video": np.concatenate((video.mean(axis=1), video[:, -1] - video[:, 0]), axis=1),
        "state": states.reshape(count, -1),
        "instruction": instructions,
    }
    selected = {
        "video_only": ("video",),
        "state_only": ("state",),
        "instruction_only": ("instruction",),
        "video_state_instruction": ("video", "state", "instruction"),
    }
    if arm not in selected:
        raise ValueError(f"unknown modality arm: {arm}")
    return np.concatenate([parts[name] for name in selected[arm]], axis=1)


def candidate_features(observation: np.ndarray, option_embeddings: np.ndarray) -> np.ndarray:
    context = np.asarray(observation, dtype=np.float32)
    options = np.asarray(option_embeddings, dtype=np.float32)
    if context.ndim != 2 or options.shape != (OPTION_COUNT, OPTION_FEATURE_SIZE):
        raise ValueError("unexpected observation or option embedding shape")
    if not np.isfinite(context).all() or not np.isfinite(options).all():
        raise ValueError("candidate features contain non-finite values")
    context = np.broadcast_to(context[:, None, :], (len(context), OPTION_COUNT, context.shape[1]))
    option_matrix = np.broadcast_to(
        options[None, :, :], (len(context), OPTION_COUNT, options.shape[1])
    )
    return np.concatenate((context, option_matrix), axis=2).astype(np.float32, copy=True)


def fit_standardizer(train_features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(train_features, dtype=np.float64)
    if values.ndim != 3 or not np.isfinite(values).all():
        raise ValueError("training candidate features must be finite [N,options,D]")
    mean = values.reshape(-1, values.shape[-1]).mean(axis=0).astype(np.float32)
    std = values.reshape(-1, values.shape[-1]).std(axis=0).astype(np.float32)
    std[std < 1e-6] = 1.0
    return mean, std


def apply_standardizer(values: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    features = np.asarray(values, dtype=np.float32)
    if features.ndim != 3 or features.shape[-1] != len(mean) or len(mean) != len(std):
        raise ValueError("candidate features do not match fitted standardizer")
    if not np.isfinite(features).all() or not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError("standardization inputs contain non-finite values")
    return (features - mean[None, None, :]) / std[None, None, :]


def decision_metrics(gold: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    targets = np.asarray(gold, dtype=np.int64)
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.shape != (len(targets), OPTION_COUNT) or len(targets) == 0:
        raise ValueError("probabilities must have shape [nonempty samples,3]")
    if not np.isfinite(probs).all() or np.any(probs < 0) or np.any(probs > 1):
        raise ValueError("probabilities are invalid")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("probabilities must sum to one")
    prediction = probs.argmax(axis=1)
    confusion = np.zeros((OPTION_COUNT, OPTION_COUNT), dtype=np.int64)
    np.add.at(confusion, (targets, prediction), 1)
    supports = confusion.sum(axis=1)
    recalls = np.divide(
        confusion.diagonal(),
        supports,
        out=np.zeros(OPTION_COUNT, dtype=np.float64),
        where=supports > 0,
    )
    predicted_support = confusion.sum(axis=0)
    precision = np.divide(
        confusion.diagonal(),
        predicted_support,
        out=np.zeros(OPTION_COUNT, dtype=np.float64),
        where=predicted_support > 0,
    )
    f1 = np.divide(
        2 * precision * recalls,
        precision + recalls,
        out=np.zeros(OPTION_COUNT, dtype=np.float64),
        where=(precision + recalls) > 0,
    )
    one_hot = np.eye(OPTION_COUNT, dtype=np.float64)[targets]
    confidence = probs.max(axis=1)
    correct = prediction == targets
    ece = 0.0
    for lower in np.linspace(0, 1, 11)[:-1]:
        upper = lower + 0.1
        mask = (confidence >= lower) & ((confidence < upper) | (upper >= 1 and confidence <= upper))
        if np.any(mask):
            ece += float(mask.mean()) * abs(
                float(correct[mask].mean()) - float(confidence[mask].mean())
            )
    return {
        "count": int(len(targets)),
        "accuracy": float(correct.mean()),
        "balanced_accuracy": float(recalls.mean()),
        "macro_f1": float(f1.mean()),
        "nll": float(-np.log(np.clip(probs[np.arange(len(targets)), targets], 1e-12, 1)).mean()),
        "brier": float(np.square(probs - one_hot).sum(axis=1).mean()),
        "ece_10_equal_width": float(ece),
        "mean_confidence": float(confidence.mean()),
        "class_support": {OPTION_IDS[i]: int(supports[i]) for i in range(OPTION_COUNT)},
        "confusion_matrix_rows_gold_columns_pred": confusion.tolist(),
    }


def _encode_options(text_model_path: Path) -> np.ndarray:
    import torch
    from transformers import AutoModel, AutoTokenizer

    weights = text_model_path / "model.safetensors"
    expected = "cf1e4e2d420c664973037c3c73125d7a8fc69952495093ef8f50596f8943a433"
    if sha256_file(weights) != expected:
        raise ValueError("pinned MiniLM-L3 checkpoint SHA-256 mismatch")
    model, loading = AutoModel.from_pretrained(
        text_model_path,
        local_files_only=True,
        trust_remote_code=False,
        output_loading_info=True,
    )
    if loading["missing_keys"] or loading["unexpected_keys"] or loading["mismatched_keys"]:
        raise ValueError("MiniLM-L3 did not load strictly")
    if sum(parameter.numel() for parameter in model.parameters()) != 17_389_824:
        raise ValueError("MiniLM-L3 parameter count differs from pinned audit")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(
        text_model_path, local_files_only=True, trust_remote_code=False
    )
    tokens = tokenizer(
        list(OPTION_TEXTS), padding=True, truncation=True, max_length=128, return_tensors="pt"
    )
    with torch.inference_mode():
        hidden = model(**tokens).last_hidden_state
        mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(axis=1) / mask.sum(axis=1).clamp_min(1)
    result = pooled.cpu().numpy().astype(np.float32)
    if result.shape != (OPTION_COUNT, OPTION_FEATURE_SIZE) or not np.isfinite(result).all():
        raise ValueError("MiniLM-L3 produced invalid option features")
    return result


def _evaluate_model(torch, model, features, labels, batch_size: int = 128):
    model.eval()
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            logits = model(torch.from_numpy(features[start : start + batch_size]))
            chunks.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    probabilities = np.concatenate(chunks)
    return decision_metrics(labels, probabilities), probabilities


def _group_bootstrap_difference(
    gold: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    groups: list[str],
    *,
    repetitions: int = 2_000,
    seed: int = SEED,
) -> dict[str, Any]:
    unique = sorted(set(groups))
    if len(unique) < 2:
        raise ValueError("paired scene bootstrap needs at least two groups")
    group_indices = {group: np.flatnonzero(np.asarray(groups) == group) for group in unique}
    rng = np.random.default_rng(seed)
    accuracy_diffs = []
    nll_diffs = []
    for _ in range(repetitions):
        chosen = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([group_indices[group] for group in chosen])
        target = gold[indices]
        acc_left = (left[indices].argmax(axis=1) == target).mean()
        acc_right = (right[indices].argmax(axis=1) == target).mean()
        nll_left = -np.log(np.clip(left[indices, target], 1e-12, 1)).mean()
        nll_right = -np.log(np.clip(right[indices, target], 1e-12, 1)).mean()
        accuracy_diffs.append(float(acc_left - acc_right))
        nll_diffs.append(float(nll_left - nll_right))
    return {
        "unit": "scene_group",
        "repetitions": repetitions,
        "seed": seed,
        "difference_direction": "left minus right",
        "accuracy_percentile_95": np.quantile(accuracy_diffs, [0.025, 0.975]).tolist(),
        "nll_percentile_95": np.quantile(nll_diffs, [0.025, 0.975]).tolist(),
    }


def fit_run(
    samples_dir: Path,
    feature_dir: Path,
    text_model_path: Path,
    output_dir: Path,
    *,
    max_epochs: int = 100,
    patience: int = 10,
    batch_size: int = 64,
) -> dict[str, Any]:
    import torch

    from tiny_omni_decision.decision import FrozenFeatureCandidateScorer, decision_loss

    if output_dir.exists():
        raise FileExistsError(output_dir)
    if max_epochs < 1 or patience < 1 or batch_size < 1:
        raise ValueError("max_epochs, patience and batch_size must be positive")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)

    samples_config_path = samples_dir / "config.json"
    feature_result_path = feature_dir / "result.json"
    sample_config = json.loads(samples_config_path.read_text(encoding="utf-8"))
    feature_result = json.loads(feature_result_path.read_text(encoding="utf-8"))
    if sha256_file(feature_dir / "frozen-features.npz") != feature_result["feature_cache_sha256"]:
        raise ValueError("frozen feature cache SHA-256 mismatch")
    if sha256_file(feature_dir / "records.jsonl") != feature_result["records_sha256"]:
        raise ValueError("frozen feature records SHA-256 mismatch")
    expected_split_hash = "b6fbca040b3d60fb136f22ca606177be8e3a121f175160b0043e203092c9b8be"
    if sample_config["split_hash"] != expected_split_hash:
        raise ValueError("sample config does not match the audited frozen scene split")
    if sha256_file(samples_config_path) != feature_result["source_samples_config_sha256"]:
        raise ValueError("frozen features use a different sample config")

    records = [
        json.loads(line)
        for line in (feature_dir / "records.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert_scene_group_integrity(records)
    if any(row["task"] != "OpenDrawer" for row in records):
        raise ValueError("feature cache contains an unexpected task")
    with np.load(feature_dir / "frozen-features.npz", allow_pickle=False) as cache:
        unique_video = cache["unique_video_features"].astype(np.float32)
        frame_ids = cache["sample_video_feature_ids"].astype(np.int64)
        text_features = cache["text_features"].astype(np.float32)
        text_ids = cache["sample_text_feature_ids"].astype(np.int64)
    with np.load(samples_dir / "targets-and-inputs.npz", allow_pickle=False) as sample_arrays:
        actions = sample_arrays["action_targets"].astype(np.float32)
        states = sample_arrays["state_sequences"].astype(np.float32)
    if (
        len(records) != len(actions)
        or frame_ids.shape != (len(records), 4)
        or text_ids.shape != (len(records),)
    ):
        raise ValueError("record, label and feature row counts differ")
    if frame_ids.min(initial=0) < 0 or frame_ids.max(initial=-1) >= len(unique_video):
        raise ValueError("video feature index is outside the unique-frame cache")
    labels = action_y_labels(actions)
    video = unique_video[frame_ids]
    instructions = text_features[text_ids]
    split = np.asarray([row["split"] for row in records])
    train_mask = split == "train"
    validation_mask = split == "validation"
    if not train_mask.any() or not validation_mask.any():
        raise ValueError("both frozen train and validation samples are required")
    train_groups = {records[i]["scene_group"] for i in np.flatnonzero(train_mask)}
    validation_groups = {records[i]["scene_group"] for i in np.flatnonzero(validation_mask)}
    if train_groups & validation_groups:
        raise ValueError("frozen train and validation scene groups overlap")

    option_embeddings = _encode_options(text_model_path)
    outputs = {}
    model_predictions = {}
    histories = {}
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=False, exist_ok=False)
    start_utc = datetime.now(UTC).isoformat()
    started = time.perf_counter()
    arm_order = ("instruction_only", "video_only", "state_only", "video_state_instruction")
    for arm_index, arm in enumerate(arm_order):
        contexts = observation_features(video, states, instructions, arm)
        raw_candidates = candidate_features(contexts, option_embeddings)
        mean, std = fit_standardizer(raw_candidates[train_mask])
        x_train = apply_standardizer(raw_candidates[train_mask], mean, std)
        x_val = apply_standardizer(raw_candidates[validation_mask], mean, std)
        y_train = labels[train_mask]
        y_val = labels[validation_mask]

        torch.manual_seed(SEED)
        model = FrozenFeatureCandidateScorer(feature_size=x_train.shape[-1], hidden_size=64)
        trainable_parameters = sum(parameter.numel() for parameter in model.parameters())
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        x_train_tensor = torch.from_numpy(x_train)
        y_train_tensor = torch.from_numpy(y_train)
        history = []
        best_state = None
        best_nll = math.inf
        best_epoch = 0
        best_val_probs = None
        stale_epochs = 0
        for epoch in range(1, max_epochs + 1):
            model.train()
            generator = torch.Generator(device="cpu").manual_seed(SEED + epoch + arm_index * 10_000)
            permutation = torch.randperm(len(y_train), generator=generator)
            batch_losses = []
            for begin in range(0, len(y_train), batch_size):
                indices = permutation[begin : begin + batch_size]
                logits = model(x_train_tensor[indices])
                loss, _, _ = decision_loss(logits, y_train_tensor[indices], brier_weight=0.2)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite training loss in {arm} epoch {epoch}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                batch_losses.append(float(loss.detach()))
            train_metrics, _ = _evaluate_model(torch, model, x_train, y_train)
            val_metrics, val_probs = _evaluate_model(torch, model, x_val, y_val)
            history.append(
                {
                    "epoch": epoch,
                    "train_loss_mean": float(np.mean(batch_losses)),
                    "train": train_metrics,
                    "validation": val_metrics,
                    "validation_selection_metric": "nll",
                }
            )
            if val_metrics["nll"] < best_nll - 1e-4:
                best_nll = val_metrics["nll"]
                best_epoch = epoch
                best_state = {
                    name: value.detach().clone() for name, value in model.state_dict().items()
                }
                best_val_probs = val_probs.copy()
                stale_epochs = 0
            else:
                stale_epochs += 1
            if stale_epochs >= patience:
                break
        if best_state is None or best_val_probs is None:
            raise RuntimeError(f"no selected checkpoint for {arm}")
        model.load_state_dict(best_state, strict=True)
        train_metrics, _ = _evaluate_model(torch, model, x_train, y_train)
        val_metrics, val_probs = _evaluate_model(torch, model, x_val, y_val)
        outputs[arm] = {
            "best_epoch": best_epoch,
            "completed_epochs": len(history),
            "trainable_parameters": trainable_parameters,
            "feature_dimensions": int(x_train.shape[-1]),
            "train": train_metrics,
            "validation": val_metrics,
            "training_curve": history,
        }
        model_predictions[arm] = val_probs
        histories[arm] = history

        arm_dir = output_dir / arm
        arm_dir.mkdir(parents=True, exist_ok=False)
        torch.save(
            {
                "state_dict": best_state,
                "feature_mean": torch.from_numpy(mean.copy()),
                "feature_std": torch.from_numpy(std.copy()),
                "arm": arm,
                "best_epoch": best_epoch,
                "seed": SEED,
                "feature_dimensions": int(x_train.shape[-1]),
                "option_ids": list(OPTION_IDS),
                "option_texts": list(OPTION_TEXTS),
                "deadband": DEADBAND,
            },
            arm_dir / "best.pt",
        )
        (arm_dir / "training-history.jsonl").write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in history),
            encoding="utf-8",
        )
        predictions = []
        validation_indices = np.flatnonzero(validation_mask)
        for offset, original_index in enumerate(validation_indices):
            probabilities = val_probs[offset].tolist()
            predictions.append(
                {
                    "sample_id": records[original_index]["sample_id"],
                    "scene_group": records[original_index]["scene_group"],
                    "instruction": records[original_index]["instruction"],
                    "gold_option_id": OPTION_IDS[int(labels[original_index])],
                    "predicted_option_id": OPTION_IDS[int(np.argmax(probabilities))],
                    "probabilities": dict(zip(OPTION_IDS, probabilities, strict=True)),
                }
            )
        (arm_dir / "validation-predictions.jsonl").write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in predictions),
            encoding="utf-8",
        )

    val_indices = np.flatnonzero(validation_mask)
    joint_context = observation_features(video, states, instructions, "video_state_instruction")
    joint_raw = candidate_features(joint_context, option_embeddings)
    joint_dir = output_dir / "video_state_instruction"
    state = torch.load(joint_dir / "best.pt", map_location="cpu", weights_only=True)
    joint_model = FrozenFeatureCandidateScorer(
        feature_size=int(state["feature_dimensions"]), hidden_size=64
    )
    joint_model.load_state_dict(state["state_dict"], strict=True)
    joint_model.eval()
    joint_mean = (
        state["feature_mean"].numpy()
        if torch.is_tensor(state["feature_mean"])
        else state["feature_mean"]
    )
    joint_std = (
        state["feature_std"].numpy()
        if torch.is_tensor(state["feature_std"])
        else state["feature_std"]
    )
    joint_x = apply_standardizer(joint_raw[validation_mask], joint_mean, joint_std)
    video_end = VIDEO_FEATURE_SIZE
    state_end = video_end + STATE_FEATURE_SIZE
    instruction_end = state_end + INSTRUCTION_FEATURE_SIZE
    ablation_results = {}
    for name, start, end in (
        ("video_zeroed", 0, video_end),
        ("state_zeroed", video_end, state_end),
        ("instruction_zeroed", state_end, instruction_end),
    ):
        altered = joint_x.copy()
        altered[:, :, start:end] = 0.0
        ablation_results[name], _ = _evaluate_model(
            torch, joint_model, altered, labels[validation_mask]
        )
    shuffled_video = video[validation_mask].copy()
    validation_records = [records[i] for i in val_indices]
    rng = np.random.default_rng(SEED)
    for instruction in sorted({row["instruction"] for row in validation_records}):
        local = np.asarray(
            [i for i, row in enumerate(validation_records) if row["instruction"] == instruction]
        )
        if len(local) > 1:
            shuffled_video[local] = shuffled_video[rng.permutation(local)]
    shuffled_context = observation_features(
        shuffled_video,
        states[validation_mask],
        instructions[validation_mask],
        "video_state_instruction",
    )
    shuffled_x = apply_standardizer(
        candidate_features(shuffled_context, option_embeddings), joint_mean, joint_std
    )
    ablation_results["video_shuffled_within_instruction"], _ = _evaluate_model(
        torch, joint_model, shuffled_x, labels[validation_mask]
    )
    validation_gold = labels[validation_mask]
    group_ids = [row["scene_group"] for row in validation_records]
    bootstrap = _group_bootstrap_difference(
        validation_gold,
        model_predictions["video_state_instruction"],
        model_predictions["instruction_only"],
        group_ids,
    )

    validation_predictions = []
    for i, original_index in enumerate(val_indices):
        row = records[original_index]
        validation_predictions.append(
            {
                "sample_id": row["sample_id"],
                "scene_group": row["scene_group"],
                "instruction": row["instruction"],
                "gold_option_id": OPTION_IDS[int(labels[original_index])],
                "arms": {
                    arm: {
                        "predicted_option_id": OPTION_IDS[
                            int(np.argmax(model_predictions[arm][i]))
                        ],
                        "probabilities": dict(
                            zip(OPTION_IDS, model_predictions[arm][i].tolist(), strict=True)
                        ),
                    }
                    for arm in arm_order
                },
            }
        )
    (output_dir / "validation-predictions.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in validation_predictions),
        encoding="utf-8",
    )

    config = {
        "schema_version": 1,
        "task": "RoboCasa OpenDrawer next 1 Hz robot-frame Y action option",
        "target_definition": (
            "action[6] < -0.05 => negative_y; abs(action[6]) <= 0.05 => neutral_y; "
            "action[6] > 0.05 => positive_y"
        ),
        "target_threshold_status": (
            "exploratory and not preregistered; threshold was chosen after source data inspection"
        ),
        "option_ids": list(OPTION_IDS),
        "option_texts": list(OPTION_TEXTS),
        "seed": SEED,
        "split_manifest_sha256": sha256_file(samples_dir / "config.json"),
        "sample_records_sha256": feature_result["records_sha256"],
        "feature_cache_sha256": feature_result["feature_cache_sha256"],
        "encoders_frozen": True,
        "encoder_parameters_frozen": feature_result["dino_parameters_frozen"]
        + feature_result["text_parameters_frozen"],
        "modality_arms": list(arm_order),
        "feature_aggregation": (
            "video: 4-frame mean plus last-minus-first; state: 4x16 flatten; "
            "text: frozen MiniLM instruction mean; option texts use the same frozen MiniLM"
        ),
        "normalization": "per-feature mean/std fit on train only; constant std set to 1",
        "max_epochs": max_epochs,
        "patience": patience,
        "min_delta_validation_nll": 1e-4,
        "optimizer": "AdamW(lr=0.001, weight_decay=0.0001)",
        "loss": "cross_entropy + 0.2 * multiclass_brier",
        "batch_size": batch_size,
        "checkpoint_selection": "minimum validation NLL with early stopping",
        "target_archive_used": False,
        "sealed_audit_used": False,
    }
    config_path = output_dir / "config.json"
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    result = {
        "schema_version": 1,
        "status": "completed",
        "started_utc": start_utc,
        "completed_utc": datetime.now(UTC).isoformat(),
        "elapsed_seconds": time.perf_counter() - started,
        "device": "cpu",
        "gpu_used": False,
        "source_commit": feature_result["source_commit"],
        "source_sample_config_sha256": feature_result["source_samples_config_sha256"],
        "config_sha256": sha256_file(config_path),
        "run_settings": {"seed": SEED, "arms": list(arm_order)},
        "train": {
            "samples": int(train_mask.sum()),
            "episodes": len({records[i]["episode_index"] for i in np.flatnonzero(train_mask)}),
            "scene_groups": len(train_groups),
        },
        "validation": {
            "samples": int(validation_mask.sum()),
            "episodes": len({records[i]["episode_index"] for i in val_indices}),
            "scene_groups": len(validation_groups),
        },
        "selection_note": (
            "Validation was exposed to aggregate data-quality inspection; these metrics are "
            "development evidence, not blind evaluation."
        ),
        "arms": outputs,
        "joint_inference_ablation": ablation_results,
        "paired_scene_bootstrap_joint_minus_instruction_only": bootstrap,
        "scene_bootstrap_caveat": (
            "Validation selected checkpoints, so intervals are descriptive and post-selection."
        ),
        "runner_sha256": sha256_file(Path(__file__)),
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--text-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    result = fit_run(
        args.samples,
        args.features,
        args.text_model,
        args.output,
        max_epochs=args.max_epochs,
        patience=args.patience,
        batch_size=args.batch_size,
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "elapsed_seconds": result["elapsed_seconds"],
                "arms": {
                    key: {
                        "best_epoch": value["best_epoch"],
                        "validation_accuracy": value["validation"]["accuracy"],
                        "validation_nll": value["validation"]["nll"],
                    }
                    for key, value in result["arms"].items()
                },
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
