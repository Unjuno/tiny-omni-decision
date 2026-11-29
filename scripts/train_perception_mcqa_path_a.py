"""Fit fixed Path A readouts over frozen Perception video/text features."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch.nn import functional as F

from scripts.extract_perception_mcqa_text_features import (
    CHECKPOINT_SHA256 as TEXT_CHECKPOINT_SHA256,
)
from scripts.extract_perception_mcqa_text_features import (
    MODEL_ID as TEXT_MODEL_ID,
)
from scripts.extract_perception_mcqa_text_features import (
    MODEL_REVISION as TEXT_MODEL_REVISION,
)
from scripts.extract_perception_mcqa_text_features import (
    sha256_file,
)
from tiny_omni_decision.mcqa_integrity import split_unique_choice_rows
from tiny_omni_decision.perception_video_text_readout import (
    PooledVideoTextScorer,
    SequenceVideoTextScorer,
    TextOnlyScorer,
    VideoOnlyScorer,
)

SEED = 17
TOTAL_UPDATES = 8_192
EVALUATION_INTERVAL = 128
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-3
MIN_DELTA = 1e-6
BOOTSTRAP_REPLICATES = 2_000
BOOTSTRAP_SEED = 17017
VIDEOPRISM_MODEL_ID = "google/videoprism-base-f16r288"
VIDEOPRISM_MODEL_REVISION = "be719a406d563b66f0ac969e7c94bab8e997c81a"
VIDEOPRISM_CHECKPOINT_SHA256 = "61fa62eedbe4f8d4ba76a99a8b79abd0137426a4931c48204ab70446b6411f29"


def categorical_metrics(logits: np.ndarray, targets: np.ndarray) -> dict[str, Any]:
    values = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(targets, dtype=np.int64)
    if values.ndim != 2 or values.shape[1] != 3 or labels.shape != (len(values),):
        raise ValueError("expected three-choice logits and one target per row")
    if not len(values) or not np.isfinite(values).all() or np.any((labels < 0) | (labels >= 3)):
        raise ValueError("empty, non-finite, or invalid decision examples")
    shifted = values - values.max(axis=1, keepdims=True)
    exp_values = np.exp(shifted)
    probabilities = exp_values / exp_values.sum(axis=1, keepdims=True)
    prediction = probabilities.argmax(axis=1)
    correct = prediction == labels
    one_hot = np.eye(3, dtype=np.float64)[labels]
    confidence = probabilities.max(axis=1)
    ece = 0.0
    for index in range(10):
        low, high = index / 10, (index + 1) / 10
        mask = (confidence >= low) & (confidence <= high if index == 9 else confidence < high)
        if mask.any():
            ece += float(mask.mean()) * abs(
                float(correct[mask].mean()) - float(confidence[mask].mean())
            )
    return {
        "count": int(len(labels)),
        "accuracy": float(correct.mean()),
        "nll": float(
            -np.log(np.maximum(probabilities[np.arange(len(labels)), labels], 1e-15)).mean()
        ),
        "brier": float(((probabilities - one_hot) ** 2).sum(axis=1).mean()),
        "ece_10": float(ece),
        "mean_confidence": float(confidence.mean()),
        "probabilities": probabilities,
        "prediction": prediction,
    }


def metrics_by_reasoning(
    logits: np.ndarray, targets: np.ndarray, reasoning_types: list[str]
) -> dict[str, Any]:
    if len(reasoning_types) != len(targets):
        raise ValueError("reasoning types must align with targets")
    result = {"overall": categorical_metrics(logits, targets)}
    for task in sorted(set(reasoning_types)):
        mask = np.asarray([value == task for value in reasoning_types], dtype=bool)
        result[task] = categorical_metrics(logits[mask], targets[mask])
    task_metrics = [result[key] for key in sorted(set(reasoning_types))]
    result["macro_reasoning"] = {
        key: float(np.mean([row[key] for row in task_metrics]))
        for key in ("accuracy", "nll", "brier", "ece_10")
    }
    result["reasoning_counts"] = dict(Counter(reasoning_types))
    return result


def uniform_chance_metrics(count: int) -> dict[str, float | int]:
    if count < 1:
        raise ValueError("uniform baseline requires at least one example")
    return {
        "count": count,
        "accuracy_expected": 1 / 3,
        "nll": float(np.log(3.0)),
        "brier": 2 / 3,
        "ece_10_expected": 0.0,
        "mean_confidence": 1 / 3,
    }


def equal_logit_mean(logit_arrays: list[np.ndarray]) -> np.ndarray:
    if len(logit_arrays) < 2:
        raise ValueError("an ensemble requires at least two prediction arrays")
    values = [np.asarray(logits, dtype=np.float64) for logits in logit_arrays]
    if any(
        item.ndim != 2 or item.shape[1] != 3 or not np.isfinite(item).all() for item in values
    ) or any(item.shape != values[0].shape for item in values[1:]):
        raise ValueError("ensemble inputs must be aligned finite three-choice logits")
    return np.mean(np.stack(values), axis=0)


def _without_prediction_arrays(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _without_prediction_arrays(item)
            for key, item in value.items()
            if key not in {"probabilities", "prediction"}
        }
    if isinstance(value, list):
        return [_without_prediction_arrays(item) for item in value]
    return value


def paired_video_group_bootstrap(
    reference_logits: np.ndarray,
    perturbed_logits: np.ndarray,
    targets: np.ndarray,
    video_ids: list[str],
    *,
    repetitions: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    reference = np.asarray(reference_logits).argmax(axis=1) == np.asarray(targets)
    perturbed = np.asarray(perturbed_logits).argmax(axis=1) == np.asarray(targets)
    if len(reference) != len(video_ids) or len(perturbed) != len(video_ids):
        raise ValueError("bootstrap inputs must have one row per validation question")
    groups: dict[str, list[int]] = {}
    for index, video_id in enumerate(video_ids):
        groups.setdefault(video_id, []).append(index)
    names = sorted(groups)
    group_delta = np.asarray(
        [
            (
                perturbed[groups[name]].astype(np.int8) - reference[groups[name]].astype(np.int8)
            ).sum()
            for name in names
        ],
        dtype=np.float64,
    )
    group_count = np.asarray([len(groups[name]) for name in names], dtype=np.float64)
    if len(names) < 2 or repetitions < 1:
        raise ValueError("paired bootstrap requires at least two groups and one replicate")
    point = float((perturbed.astype(np.float64) - reference.astype(np.float64)).mean())
    rng = np.random.default_rng(seed)
    draws = np.empty(repetitions, dtype=np.float64)
    for rep in range(repetitions):
        sampled = rng.integers(0, len(names), size=len(names))
        draws[rep] = group_delta[sampled].sum() / group_count[sampled].sum()
    return {
        "delta_accuracy_perturbed_minus_reference": point,
        "ci_95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
        "bootstrap_replicates": repetitions,
        "bootstrap_seed": seed,
        "resampling_unit": "video_id; all questions for each sampled video travel together",
    }


def paired_video_group_bootstrap_by_reasoning(
    reference_logits: np.ndarray,
    perturbed_logits: np.ndarray,
    targets: np.ndarray,
    video_ids: list[str],
    reasoning_types: list[str],
    *,
    repetitions: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Estimate paired accuracy changes separately, resampling whole videos per type."""
    labels = np.asarray(targets, dtype=np.int64)
    if len(video_ids) != len(labels) or len(reasoning_types) != len(labels):
        raise ValueError("video IDs and reasoning types must align with targets")
    result = {}
    for offset, reasoning_type in enumerate(sorted(set(reasoning_types))):
        indices = np.flatnonzero(np.asarray(reasoning_types) == reasoning_type)
        group_count = len({video_ids[index] for index in indices})
        result[reasoning_type] = {
            "count": int(len(indices)),
            "unique_video_groups": group_count,
            **paired_video_group_bootstrap(
                np.asarray(reference_logits)[indices],
                np.asarray(perturbed_logits)[indices],
                labels[indices],
                [video_ids[index] for index in indices],
                repetitions=repetitions,
                seed=seed + offset,
            ),
        }
    return result


def _load_rows(path: Path, expected_sha256: str) -> list[dict[str, Any]]:
    if sha256_file(path) != expected_sha256:
        raise ValueError(f"corpus file hash mismatch: {path}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if not rows:
        raise ValueError(f"empty corpus split: {path}")
    return rows


def _verify_npz_features(
    path: Path,
    *,
    sample_ids: list[str],
    expected_sha256: str,
    expected_shape: tuple[int, ...],
) -> np.ndarray:
    if sha256_file(path) != expected_sha256:
        raise ValueError(f"feature archive hash mismatch: {path}")
    with np.load(path, allow_pickle=False) as archive:
        stored_ids = archive["sample_ids"].tolist()
        values = np.asarray(archive["features"], dtype=np.float32)
    if stored_ids != sample_ids:
        raise ValueError(f"feature sample order mismatch: {path}")
    if values.shape != expected_shape or not np.isfinite(values).all():
        raise ValueError(f"feature shape or finite-value check failed: {path}")
    return values


def _manifest_path_string(value: str | Path, *, windows: bool | None = None) -> str:
    """Translate WSL drive paths when the manifest is consumed on Windows."""
    raw = os.fspath(value)
    use_windows_paths = os.name == "nt" if windows is None else windows
    match = re.fullmatch(r"/mnt/([A-Za-z])/(.+)", raw)
    if use_windows_paths and match:
        return f"{match.group(1).upper()}:/{match.group(2)}"
    return raw


def load_inputs(
    *,
    corpus_root: Path,
    text_feature_root: Path,
    video_feature_root: Path,
    video_feature_manifest_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    corpus_root = corpus_root.resolve(strict=True)
    corpus_manifest_path = corpus_root / "manifest.json"
    corpus_manifest = json.loads(corpus_manifest_path.read_text(encoding="utf-8"))
    text_manifest_path = text_feature_root / "feature-manifest.json"
    text_manifest = json.loads(text_manifest_path.read_text(encoding="utf-8"))
    video_manifest = json.loads(video_feature_manifest_path.read_text(encoding="utf-8"))
    video_run_metadata_path = video_feature_root / "run-metadata.json"
    video_run_metadata = json.loads(video_run_metadata_path.read_text(encoding="utf-8"))
    if text_manifest.get("status") != "PASS_FROZEN_BERT_MINI_TEXT_FEATURES":
        raise ValueError("text feature manifest is not complete")
    if (
        text_manifest.get("model_id") != TEXT_MODEL_ID
        or text_manifest.get("model_revision") != TEXT_MODEL_REVISION
    ):
        raise ValueError("unexpected frozen text model")
    if text_manifest.get("checkpoint_sha256") != TEXT_CHECKPOINT_SHA256:
        raise ValueError("text checkpoint hash differs from the pinned model")
    corpus_hash = sha256_file(corpus_manifest_path)
    if text_manifest.get("corpus_manifest_sha256") != corpus_hash:
        raise ValueError("text features were generated for a different corpus manifest")
    if video_manifest.get("status") != "PASS_FROZEN_VIDEOPRISM_FEATURES":
        raise ValueError("video feature manifest is not complete")
    if (
        video_run_metadata.get("status") != "complete"
        or video_run_metadata.get("feature_manifest_sha256")
        != sha256_file(video_feature_manifest_path)
        or video_run_metadata.get("config") != video_manifest.get("config")
    ):
        raise ValueError("video run metadata does not bind this completed feature manifest")
    video_config = video_manifest.get("config", {})
    if (
        video_config.get("model_id") != VIDEOPRISM_MODEL_ID
        or video_config.get("model_revision") != VIDEOPRISM_MODEL_REVISION
        or video_config.get("checkpoint_sha256") != VIDEOPRISM_CHECKPOINT_SHA256
        or video_config.get("frame_count") != 8
        or video_config.get("feature_layout") != "one spatial-token mean per ordered frame: [8,768]"
    ):
        raise ValueError("video feature manifest differs from the pinned VideoPrism contract")

    rows_by_split = {}
    text_by_split = {}
    for split, filename in (("train", "train.jsonl"), ("validation", "validation.jsonl")):
        rows = _load_rows(corpus_root / filename, corpus_manifest["records"][split]["sha256"])
        ids = [str(row["sample_id"]) for row in rows]
        text_path = text_feature_root / text_manifest["splits"][split]["path"]
        text_values = _verify_npz_features(
            text_path,
            sample_ids=ids,
            expected_sha256=text_manifest["splits"][split]["sha256"],
            expected_shape=(len(rows), 3, 256),
        )
        rows_by_split[split] = rows
        text_by_split[split] = text_values

    video_manifest_records = video_manifest.get("records", [])
    if not video_manifest_records:
        raise ValueError("video feature manifest has no records")
    videos: dict[tuple[str, str], np.ndarray] = {}
    media_hashes: dict[tuple[str, str], str] = {}
    for record in video_manifest_records:
        key = (record["split"], str(record["video_id"]))
        if key in videos:
            raise ValueError("duplicate video feature key")
        path = Path(_manifest_path_string(record["feature_path"])).resolve(strict=True)
        if not path.is_relative_to(video_feature_root.resolve(strict=True)):
            raise ValueError("video feature path points outside the frozen feature directory")
        if sha256_file(path) != record["feature_file_sha256"]:
            raise ValueError(f"video feature file hash mismatch: {key}")
        feature = np.load(path, allow_pickle=False).astype(np.float32, copy=False)
        if feature.shape != (8, 768) or not np.isfinite(feature).all():
            raise ValueError(f"video feature has invalid shape/value: {key}")
        tensor_hash = hashlib.sha256(feature.tobytes()).hexdigest()
        if tensor_hash != record["feature_tensor_sha256"]:
            raise ValueError(f"video feature tensor hash mismatch: {key}")
        videos[key] = feature
        media_hashes[key] = str(record["media_sha256"])

    if not videos:
        raise ValueError("no frozen VideoPrism features found")
    if {key[0] for key in videos} != {"train", "validation"}:
        raise ValueError("video features are missing a split")
    rows_out: dict[str, list[dict[str, Any]]] = {}
    for split in ("train", "validation"):
        expected_videos = {str(row["video_id"]) for row in rows_by_split[split]}
        observed_videos = {video_id for feature_split, video_id in videos if feature_split == split}
        if observed_videos != expected_videos:
            raise ValueError(f"{split} video feature IDs differ from the frozen corpus")
        values = []
        seen = set()
        for row, text in zip(rows_by_split[split], text_by_split[split], strict=True):
            key = (split, str(row["video_id"]))
            sample_id = str(row["sample_id"])
            target = row.get("target")
            if (
                key not in videos
                or sample_id in seen
                or not isinstance(target, int)
                or target not in (0, 1, 2)
            ):
                raise ValueError(f"invalid or unmatched task row: {split}:{sample_id}")
            seen.add(sample_id)
            values.append(
                {
                    "sample_id": sample_id,
                    "video_id": key[1],
                    "reasoning_type": str(row["reasoning_type"]),
                    "target": target,
                    "options": list(row["options"]),
                    "video": videos[key],
                    "text": text,
                }
            )
        rows_out[split] = values
    train_ids = {row["video_id"] for row in rows_out["train"]}
    validation_ids = {row["video_id"] for row in rows_out["validation"]}
    if train_ids & validation_ids:
        raise ValueError("question-level rows have train/validation video overlap")
    train_media = {media_hashes[("train", video_id)] for video_id in train_ids}
    valid_media = {media_hashes[("validation", video_id)] for video_id in validation_ids}
    if train_media & valid_media:
        raise ValueError("question-level rows have train/validation media identity overlap")
    return (
        {
            "corpus": corpus_manifest,
            "text": text_manifest,
            "video": video_manifest,
            "video_run_metadata": video_run_metadata,
        },
        rows_out,
        [str(record["feature_tensor_sha256"]) for record in video_manifest_records],
    )


def _normalize_train_only(
    train_rows: list[dict[str, Any]], all_rows: dict[str, list[dict[str, Any]]]
) -> dict[str, np.ndarray]:
    # Video statistics use one row per group, avoiding over-weighting videos with many questions.
    unique_video: dict[str, np.ndarray] = {}
    for row in train_rows:
        unique_video.setdefault(row["video_id"], row["video"])
    video_values = np.stack(list(unique_video.values()))
    train_text = np.concatenate([row["text"].reshape(-1, 256) for row in train_rows], axis=0)
    video_mean = video_values.reshape(-1, 768).mean(axis=0)
    video_std = video_values.reshape(-1, 768).std(axis=0).clip(1e-5)
    text_mean = train_text.mean(axis=0)
    text_std = train_text.std(axis=0).clip(1e-5)
    normalized = {}
    for split, rows in all_rows.items():
        normalized[split] = [
            {
                **row,
                "video": (row["video"] - video_mean) / video_std,
                "text": (row["text"] - text_mean) / text_std,
            }
            for row in rows
        ]
    return {
        "means": {"video": video_mean, "text": text_mean},
        "stds": {"video": video_std, "text": text_std},
        "rows": normalized,
    }


def _build_model(name: str):
    if name == "text_only":
        return TextOnlyScorer()
    if name == "video_only":
        return VideoOnlyScorer()
    if name == "pooled_video_text":
        return PooledVideoTextScorer()
    if name == "lstm_dot":
        return SequenceVideoTextScorer(attention="dot")
    if name == "lstm_cross_attention":
        return SequenceVideoTextScorer(attention="cross")
    raise ValueError(f"unknown model arm: {name}")


def _tensors(rows: list[dict[str, Any]], device: torch.device):
    videos = torch.as_tensor(
        np.stack([row["video"] for row in rows]), dtype=torch.float32, device=device
    )
    texts = torch.as_tensor(
        np.stack([row["text"] for row in rows]), dtype=torch.float32, device=device
    )
    targets = torch.as_tensor([row["target"] for row in rows], dtype=torch.long, device=device)
    return videos, texts, targets


def _evaluate(
    model,
    rows: list[dict[str, Any]],
    device: torch.device,
    *,
    model_name: str,
    batch_size: int = 256,
):
    model.eval()
    scores = []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            videos, texts, _ = _tensors(batch, device)
            if model_name == "text_only":
                logits = model(texts)
            elif model_name == "video_only":
                logits = model(videos)
            else:
                logits = model(videos, texts)
            scores.append(logits.cpu().numpy())
    return np.concatenate(scores, axis=0)


def _paired_derangement(rows: list[dict[str, Any]], seed: int = SEED) -> dict[str, str]:
    video_ids = sorted({row["video_id"] for row in rows})
    if len(video_ids) < 2:
        raise ValueError("video permutation control requires at least two videos")
    shuffled = np.random.default_rng(seed).permutation(video_ids).tolist()
    return {
        shuffled[index]: shuffled[(index + 1) % len(shuffled)] for index in range(len(shuffled))
    }


def _permute_validation_video(rows: list[dict[str, Any]], mapping: dict[str, str]):
    features = {row["video_id"]: row["video"] for row in rows}
    return [{**row, "video": features[mapping[row["video_id"]]]} for row in rows]


def _prediction_records(rows, logits):
    metrics = categorical_metrics(logits, np.asarray([row["target"] for row in rows]))
    probs = metrics["probabilities"]
    predictions = metrics["prediction"]
    return [
        {
            "sample_id": row["sample_id"],
            "video_id": row["video_id"],
            "reasoning_type": row["reasoning_type"],
            "target": row["target"],
            "prediction": int(predictions[index]),
            "probabilities": probs[index].tolist(),
        }
        for index, row in enumerate(rows)
    ]


def _save_weights(path: Path, model) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    torch.save(model.state_dict(), temporary)
    temporary.replace(path)


def _fit_arm(
    *,
    name: str,
    train_rows: list[dict[str, Any]],
    validation_rows: list[dict[str, Any]],
    output: Path,
    device: torch.device,
) -> dict[str, Any]:
    torch.manual_seed(SEED)
    model = _build_model(name).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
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
    validation_targets = np.asarray([row["target"] for row in validation_rows], dtype=np.int64)
    arm_dir = output / name
    arm_dir.mkdir()
    history_path = output / "training_history.jsonl"
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    best_score = float("inf")
    best_step = 0
    rolling_losses = []
    updates = 0
    epoch = 0
    permutation = torch.randperm(len(train_rows), generator=generator)
    cursor = 0
    run_started = time.perf_counter()
    interval_started = run_started
    previous_evaluation_step = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    while updates < TOTAL_UPDATES:
        if cursor >= len(train_rows):
            epoch += 1
            permutation = torch.randperm(len(train_rows), generator=generator)
            cursor = 0
        indices = permutation[cursor : cursor + BATCH_SIZE].to(device)
        cursor += len(indices)
        if not len(indices):
            continue
        videos, texts, targets = train_v[indices], train_t[indices], train_y[indices]
        if len(indices):
            option_permutation = (
                torch.rand((len(indices), 3), generator=generator).argsort(dim=1).to(device)
            )
            row_index = torch.arange(len(indices), device=device)[:, None]
            texts = texts[row_index, option_permutation]
            targets = (option_permutation == targets[:, None]).long().argmax(dim=1)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        learning_rate_used = float(optimizer.param_groups[0]["lr"])
        if name == "text_only":
            logits = model(texts)
        elif name == "video_only":
            logits = model(videos)
        else:
            logits = model(videos, texts)
        loss = F.cross_entropy(logits, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss in {name} at update {updates + 1}")
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        if not torch.isfinite(gradient_norm):
            raise FloatingPointError(f"non-finite gradient norm in {name} at update {updates + 1}")
        optimizer.step()
        scheduler.step()
        updates += 1
        rolling_losses.append(float(loss.detach().cpu()))
        if updates % EVALUATION_INTERVAL != 0 and updates != TOTAL_UPDATES:
            continue

        training_interval_seconds = time.perf_counter() - interval_started
        evaluation_started = time.perf_counter()
        validation_logits = _evaluate(model, validation_rows, device, model_name=name)
        evaluation_seconds = time.perf_counter() - evaluation_started
        validation_by_type = metrics_by_reasoning(
            validation_logits,
            validation_targets,
            [row["reasoning_type"] for row in validation_rows],
        )
        selection_score = validation_by_type["macro_reasoning"]["nll"]
        improved = selection_score < best_score - MIN_DELTA
        if improved:
            best_score = selection_score
            best_step = updates
            _save_weights(arm_dir / "best.pt", model)
        row = {
            "model": name,
            "step": updates,
            "epoch": epoch,
            "lr_used_last_update": learning_rate_used,
            "lr_next_update": float(optimizer.param_groups[0]["lr"]),
            "rolling_train_loss": float(np.mean(rolling_losses)),
            "gradient_norm_last_update": float(gradient_norm.detach().cpu()),
            "update_interval_optimizer_steps": updates - previous_evaluation_step,
            "training_seconds_since_previous_evaluation": training_interval_seconds,
            "validation_seconds": evaluation_seconds,
            "validation": _without_prediction_arrays(
                {key: value for key, value in validation_by_type.items() if key != "overall"}
            ),
            "validation_overall": {
                key: value
                for key, value in validation_by_type["overall"].items()
                if key not in {"probabilities", "prediction"}
            },
            "selector": {
                "score": selection_score,
                "metric": "macro mean per-reasoning-type NLL",
                "min_delta": MIN_DELTA,
                "best_step": best_step,
                "improved": improved,
            },
        }
        with history_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        rolling_losses.clear()
        previous_evaluation_step = updates
        interval_started = time.perf_counter()

    _save_weights(arm_dir / "final.pt", model)
    model.load_state_dict(torch.load(arm_dir / "best.pt", map_location=device, weights_only=True))
    selected_logits = _evaluate(model, validation_rows, device, model_name=name)
    selected_metrics = metrics_by_reasoning(
        selected_logits, validation_targets, [row["reasoning_type"] for row in validation_rows]
    )
    predictions_path = arm_dir / "validation-predictions.jsonl"
    with predictions_path.open("x", encoding="utf-8") as stream:
        for prediction in _prediction_records(validation_rows, selected_logits):
            stream.write(json.dumps(prediction, sort_keys=True) + "\n")
    return {
        "updates_completed": updates,
        "epochs_touched": epoch + 1,
        "trainable_parameters": parameter_count,
        "best_step": best_step,
        "best_macro_reasoning_nll": best_score,
        "selected_validation": _without_prediction_arrays(selected_metrics),
        "elapsed_seconds": time.perf_counter() - run_started,
        "peak_vram_bytes": int(torch.cuda.max_memory_allocated(device))
        if device.type == "cuda"
        else None,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "prediction_file": str(predictions_path),
        "prediction_file_sha256": sha256_file(predictions_path),
        "best_checkpoint_sha256": sha256_file(arm_dir / "best.pt"),
        "final_checkpoint_sha256": sha256_file(arm_dir / "final.pt"),
        "selected_logits": selected_logits,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.total_updates != TOTAL_UPDATES or args.eval_interval != EVALUATION_INTERVAL:
        raise ValueError("this preregistered run requires 8192 updates and 128-step evaluations")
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

    input_manifests, inputs, video_feature_hashes = load_inputs(
        corpus_root=args.corpus_root,
        text_feature_root=args.text_feature_root,
        video_feature_root=args.video_feature_manifest.parent,
        video_feature_manifest_path=args.video_feature_manifest,
    )
    train_rows, excluded_train = split_unique_choice_rows(inputs["train"])
    validation_rows, excluded_validation = split_unique_choice_rows(inputs["validation"])
    filtered_inputs = {"train": train_rows, "validation": validation_rows}
    normalized = _normalize_train_only(train_rows, filtered_inputs)
    rows = normalized["rows"]
    train_rows, validation_rows = rows["train"], rows["validation"]
    output.mkdir(parents=True)
    excluded_rows = [
        {"split": "train", **row} for row in excluded_train
    ] + [{"split": "validation", **row} for row in excluded_validation]
    excluded_path = output / "excluded-nonunique-choice-rows.json"
    excluded_path.write_text(json.dumps(excluded_rows, indent=2, sort_keys=True) + "\n")
    normalization_path = output / "train-only-normalization.npz"
    np.savez_compressed(
        normalization_path,
        video_mean=normalized["means"]["video"],
        video_std=normalized["stds"]["video"],
        text_mean=normalized["means"]["text"],
        text_std=normalized["stds"]["text"],
    )
    effective_config = {
        "seed": SEED,
        "device": str(device),
        "total_updates_per_arm": TOTAL_UPDATES,
        "evaluation_interval": EVALUATION_INTERVAL,
        "batch_size": BATCH_SIZE,
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "scheduler": "cosine over 8192 updates; 3% linear warmup",
        "early_stopping": False,
        "option_order_augmentation": (
            "independent uniform permutation per question/update; target remapped"
        ),
        "train_normalization": (
            "video stats per unique train video/frame; text stats over train feature occurrences"
        ),
        "checkpoint_selector": (
            "minimum macro mean reasoning-type validation NLL; min_delta=1e-6; earlier ties win"
        ),
        "rolling_train_loss_is_not_a_fixed_example_generalization_gap": True,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "corpus_manifest_sha256": sha256_file(args.corpus_root / "manifest.json"),
        "train_jsonl_sha256": input_manifests["corpus"]["records"]["train"]["sha256"],
        "validation_jsonl_sha256": input_manifests["corpus"]["records"]["validation"]["sha256"],
        "text_feature_manifest_sha256": sha256_file(
            args.text_feature_root / "feature-manifest.json"
        ),
        "video_feature_manifest_sha256": sha256_file(args.video_feature_manifest),
        "videoprism_model_id": input_manifests["video"]["config"]["model_id"],
        "videoprism_model_revision": input_manifests["video"]["config"]["model_revision"],
        "videoprism_checkpoint_sha256": input_manifests["video"]["config"]["checkpoint_sha256"],
        "videoprism_upstream_source_commit": input_manifests["video"]["config"][
            "upstream_source_commit"
        ],
        "video_feature_tensor_hashes_sha256": hashlib.sha256(
            "\n".join(sorted(video_feature_hashes)).encode("ascii")
        ).hexdigest(),
        "train_samples": len(train_rows),
        "validation_samples": len(validation_rows),
        "uniform_chance_validation": {
            reasoning_type: uniform_chance_metrics(count)
            for reasoning_type, count in sorted(
                Counter(row["reasoning_type"] for row in validation_rows).items()
            )
        },
        "train_unique_video_groups": len({row["video_id"] for row in train_rows}),
        "validation_unique_video_groups": len({row["video_id"] for row in validation_rows}),
        "arms": [
            "text_only",
            "video_only",
            "pooled_video_text",
            "lstm_dot",
            "lstm_cross_attention",
        ],
        "sealed_audit_loaded": False,
        "single_target_choice_eligibility": {
            "rule": (
                "exclude duplicate options after NFKC/casefold/token normalization; "
                "preserve frozen corpus unchanged"
            ),
            "train_rows_excluded": len(excluded_train),
            "validation_rows_excluded": len(excluded_validation),
            "excluded_rows_file_sha256": sha256_file(excluded_path),
        },
    }
    (output / "effective-config.json").write_text(json.dumps(effective_config, indent=2) + "\n")
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    started = time.perf_counter()
    arms = {}
    for name in effective_config["arms"]:
        arms[name] = _fit_arm(
            name=name,
            train_rows=train_rows,
            validation_rows=validation_rows,
            output=output,
            device=device,
        )

    validation_targets = np.asarray([row["target"] for row in validation_rows], dtype=np.int64)
    validation_reasoning = [row["reasoning_type"] for row in validation_rows]
    validation_video_ids = [row["video_id"] for row in validation_rows]
    mapping = _paired_derangement(validation_rows)
    permuted_rows = _permute_validation_video(validation_rows, mapping)
    controls = {}
    correct_logits_by_arm = {}
    permuted_logits_by_arm = {}
    for name in arms:
        checkpoint_path = output / name / "best.pt"
        model = _build_model(name).to(device)
        model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
        correct_logits = _evaluate(model, validation_rows, device, model_name=name)
        permuted_logits = _evaluate(model, permuted_rows, device, model_name=name)
        correct_logits_by_arm[name] = correct_logits
        permuted_logits_by_arm[name] = permuted_logits
        controls[name] = {
            "correct_video": _without_prediction_arrays(
                metrics_by_reasoning(correct_logits, validation_targets, validation_reasoning)
            ),
            "group_deranged_video": _without_prediction_arrays(
                metrics_by_reasoning(permuted_logits, validation_targets, validation_reasoning)
            ),
            "paired_video_group_bootstrap": paired_video_group_bootstrap(
                correct_logits,
                permuted_logits,
                validation_targets,
                validation_video_ids,
            ),
            "paired_video_group_bootstrap_by_reasoning": paired_video_group_bootstrap_by_reasoning(
                correct_logits,
                permuted_logits,
                validation_targets,
                validation_video_ids,
                validation_reasoning,
            ),
            "derangement_sha256": hashlib.sha256(
                json.dumps(mapping, sort_keys=True).encode("utf-8")
            ).hexdigest(),
        }
        if name == "text_only":
            if not np.allclose(correct_logits, permuted_logits, atol=1e-6, rtol=0.0):
                raise ValueError("text-only scores changed under video permutation")
        del model

    joint_arms = ["pooled_video_text", "lstm_dot", "lstm_cross_attention"]
    ensemble_logits = equal_logit_mean([correct_logits_by_arm[name] for name in joint_arms])
    ensemble_permuted_logits = equal_logit_mean(
        [permuted_logits_by_arm[name] for name in joint_arms]
    )
    ensemble_dir = output / "joint_equal_logit_mean"
    ensemble_dir.mkdir()
    ensemble_prediction_path = ensemble_dir / "validation-predictions.jsonl"
    with ensemble_prediction_path.open("x", encoding="utf-8") as stream:
        for prediction in _prediction_records(validation_rows, ensemble_logits):
            stream.write(json.dumps(prediction, sort_keys=True) + "\n")
    controls["joint_equal_logit_mean"] = {
        "arms": joint_arms,
        "aggregation": "unweighted arithmetic mean of raw option logits; no temperature fitting",
        "correct_video": _without_prediction_arrays(
            metrics_by_reasoning(ensemble_logits, validation_targets, validation_reasoning)
        ),
        "group_deranged_video": _without_prediction_arrays(
            metrics_by_reasoning(ensemble_permuted_logits, validation_targets, validation_reasoning)
        ),
        "paired_video_group_bootstrap": paired_video_group_bootstrap(
            ensemble_logits,
            ensemble_permuted_logits,
            validation_targets,
            validation_video_ids,
        ),
        "paired_video_group_bootstrap_by_reasoning": paired_video_group_bootstrap_by_reasoning(
            ensemble_logits,
            ensemble_permuted_logits,
            validation_targets,
            validation_video_ids,
            validation_reasoning,
        ),
        "prediction_file": str(ensemble_prediction_path),
        "prediction_file_sha256": sha256_file(ensemble_prediction_path),
        "not_used_for_checkpoint_or_model_selection": True,
    }

    model_selection = min(
        ["pooled_video_text", "lstm_dot", "lstm_cross_attention"],
        key=lambda name: arms[name]["best_macro_reasoning_nll"],
    )
    summary = {
        "status": "PASS_PATH_A_DEVELOPMENT_EVALUATION",
        "started_utc": started_utc,
        "fit_start_monotonic_seconds": started,
        "elapsed_seconds": time.perf_counter() - started,
        "effective_config": effective_config,
        "input_manifests": {
            "corpus": input_manifests["corpus"],
            "text": input_manifests["text"],
            "video": input_manifests["video"],
            "video_run_metadata": input_manifests["video_run_metadata"],
        },
        "video_feature_manifest_sha256": sha256_file(args.video_feature_manifest),
        "arms": {
            name: {key: value for key, value in result.items() if key != "selected_logits"}
            for name, result in arms.items()
        },
        "controls": controls,
        "validation_selector_best_arm": model_selection,
        "equal_logit_ensemble_is_secondary_diagnostic_only": True,
        "validation_is_blind": False,
        "scope_warning": (
            "This is a single-source video-plus-text MCQA development result. "
            "It does not establish image, audio, sensor, generation, or broad Omni quality."
        ),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--text-feature-root", type=Path, required=True)
    parser.add_argument("--video-feature-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--total-updates", type=int, default=TOTAL_UPDATES)
    parser.add_argument("--eval-interval", type=int, default=EVALUATION_INTERVAL)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
