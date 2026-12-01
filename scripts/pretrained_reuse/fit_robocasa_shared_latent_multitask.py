"""Compare action-only and shared-latent future-prediction training on OpenDrawer."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

try:
    from scripts.pretrained_reuse.fit_robocasa_open_drawer_decision import (
        OPTION_IDS,
        _group_bootstrap_difference,
        action_y_labels,
        decision_metrics,
    )
except ModuleNotFoundError:
    from fit_robocasa_open_drawer_decision import (
        OPTION_IDS,
        _group_bootstrap_difference,
        action_y_labels,
        decision_metrics,
    )

SEED = 17
EXPECTED_SPLIT_HASH = "b6fbca040b3d60fb136f22ca606177be8e3a121f175160b0043e203092c9b8be"
ACTION_DIMENSIONS = (5, 6, 7, 8, 9, 10)
AUXILIARY_WEIGHTS = {
    "continuous_action_mse": 0.2,
    "future_state_mse": 0.2,
    "future_video_latent_mse": 0.2,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def align_future_video_rows(records: list[dict[str, Any]], video_ids: np.ndarray) -> dict[int, int]:
    """Map a sample row to the next-query row whose final frame is its future."""
    if video_ids.shape != (len(records), 4):
        raise ValueError("video feature IDs must have shape [samples,4]")
    row_index = {}
    for index, row in enumerate(records):
        key = (int(row["episode_index"]), int(row["query_frame_index"]))
        if key in row_index:
            raise ValueError("duplicate episode/query sample")
        row_index[key] = index
    aligned = {}
    for index, row in enumerate(records):
        future_query = int(row["future_frame_index"])
        next_index = row_index.get((int(row["episode_index"]), future_query))
        if next_index is None:
            continue
        next_row = records[next_index]
        if (
            next_row["split"] != row["split"]
            or next_row["scene_group"] != row["scene_group"]
            or int(next_row["history_frame_indices"][-1]) != future_query
            or int(video_ids[next_index, -1]) < 0
        ):
            raise ValueError("future video target crosses episode, scene, split or time identity")
        aligned[index] = next_index
    return aligned


def _fit_normalizer(values: np.ndarray, *, axis: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.asarray(values, dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError("normalizer input contains non-finite values")
    mean = matrix.mean(axis=axis).astype(np.float32)
    std = matrix.std(axis=axis).astype(np.float32)
    std[std < 1e-5] = 1.0
    return mean, std


def _normalize(values: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    result = (np.asarray(values, dtype=np.float32) - mean) / std
    if not np.isfinite(result).all():
        raise ValueError("normalized features contain non-finite values")
    return result.astype(np.float32, copy=False)


def _load_aligned_data(samples_dir: Path, feature_dir: Path) -> dict[str, Any]:
    config_path = samples_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    feature_result = json.loads((feature_dir / "result.json").read_text(encoding="utf-8"))
    if config.get("split_hash") != EXPECTED_SPLIT_HASH:
        raise ValueError("unexpected scene split hash")
    if sha256_file(config_path) != feature_result.get("source_samples_config_sha256"):
        raise ValueError("feature cache sample config hash mismatch")
    if sha256_file(feature_dir / "records.jsonl") != feature_result.get("records_sha256"):
        raise ValueError("feature records hash mismatch")
    if sha256_file(feature_dir / "frozen-features.npz") != feature_result.get(
        "feature_cache_sha256"
    ):
        raise ValueError("feature cache hash mismatch")
    records = [
        json.loads(line)
        for line in (feature_dir / "records.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    with np.load(feature_dir / "frozen-features.npz", allow_pickle=False) as features:
        unique_video = features["unique_video_features"].astype(np.float32)
        video_ids = features["sample_video_feature_ids"].astype(np.int64)
        text_features = features["text_features"].astype(np.float32)
        text_ids = features["sample_text_feature_ids"].astype(np.int64)
    with np.load(samples_dir / "targets-and-inputs.npz", allow_pickle=False) as targets:
        states = targets["state_sequences"].astype(np.float32)
        actions = targets["action_targets"].astype(np.float32)
        future_states = targets["future_state_targets"].astype(np.float32)
    if not (
        len(records)
        == len(video_ids)
        == len(text_ids)
        == len(states)
        == len(actions)
        == len(future_states)
    ):
        raise ValueError("sample rows and cached arrays are not aligned")
    aligned = align_future_video_rows(records, video_ids)
    selected = sorted(aligned)
    if not selected:
        raise ValueError("no samples have a cached one-second-future video feature")
    target_rows = np.asarray([aligned[i] for i in selected], dtype=np.int64)
    selected_records = [records[i] for i in selected]
    split = np.asarray([row["split"] for row in selected_records])
    if not set(split) == {"train", "validation"}:
        raise ValueError("aligned data must contain train and validation samples")
    train_mask = split == "train"
    validation_mask = split == "validation"
    train_groups = {selected_records[i]["scene_group"] for i in np.flatnonzero(train_mask)}
    validation_groups = {
        selected_records[i]["scene_group"] for i in np.flatnonzero(validation_mask)
    }
    if train_groups & validation_groups:
        raise ValueError("scene groups cross train and validation")
    if video_ids.min(initial=0) < 0 or video_ids.max(initial=-1) >= len(unique_video):
        raise ValueError("video feature ID is outside the feature table")
    if np.any(video_ids[target_rows, -1] < 0):
        raise ValueError("future video feature ID is invalid")

    video = unique_video[video_ids[np.asarray(selected), :]]
    instruction = text_features[text_ids[np.asarray(selected)]]
    state = states[np.asarray(selected)]
    action = actions[np.asarray(selected)]
    future_state = future_states[np.asarray(selected)]
    future_video = unique_video[video_ids[target_rows, -1]]
    labels = action_y_labels(action)
    if not all(
        np.isfinite(value).all()
        for value in (video, instruction, state, action, future_state, future_video)
    ):
        raise ValueError("aligned training data contains non-finite values")
    return {
        "records": selected_records,
        "indices": np.asarray(selected),
        "future_video_rows": target_rows,
        "future_video_target_coverage": len(aligned) / len(records),
        "split": split,
        "train_mask": train_mask,
        "validation_mask": validation_mask,
        "video": video,
        "instruction": instruction,
        "state": state,
        "action": action,
        "future_state": future_state,
        "future_video": future_video,
        "labels": labels,
        "sample_config_sha256": sha256_file(config_path),
        "feature_cache_sha256": feature_result["feature_cache_sha256"],
        "feature_records_sha256": feature_result["records_sha256"],
        "source_commit": feature_result["source_commit"],
    }


class SharedLatentMultiTask:
    """Lazy Torch model factory so CPU-only CI can import the module."""

    @staticmethod
    def build(torch):
        from torch import nn

        class Model(nn.Module):
            def __init__(self, future_state_size: int):
                super().__init__()
                self.video_lstm = nn.LSTM(768, 48, batch_first=True)
                self.state_lstm = nn.LSTM(16, 48, batch_first=True)
                self.video_projection = nn.Linear(48, 64)
                self.state_projection = nn.Linear(48, 64)
                self.text_projection = nn.Sequential(nn.Linear(384, 64), nn.GELU())
                self.modality_embedding = nn.Embedding(3, 64)
                self.temporal_embedding = nn.Parameter(torch.zeros(1, 4, 64))
                nn.init.normal_(self.temporal_embedding, std=0.02)
                self.latent_queries = nn.Parameter(torch.zeros(1, 2, 64))
                nn.init.normal_(self.latent_queries, std=0.02)
                self.cross_attention = nn.MultiheadAttention(64, 4, batch_first=True)
                self.attention_norm = nn.LayerNorm(64)
                self.feed_forward = nn.Sequential(
                    nn.Linear(64, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 64)
                )
                self.output_norm = nn.LayerNorm(64)
                self.decision_head = nn.Linear(64, 3)
                self.action_head = nn.Linear(64, len(ACTION_DIMENSIONS))
                self.future_state_head = nn.Linear(64, future_state_size)
                self.future_video_head = nn.Linear(64, 768)

            def forward(self, video, state, instruction):
                video_sequence, _ = self.video_lstm(video)
                state_sequence, _ = self.state_lstm(state)
                video_tokens = self.video_projection(video_sequence)
                state_tokens = self.state_projection(state_sequence)
                time_embedding = self.temporal_embedding
                modality = self.modality_embedding.weight
                video_tokens = video_tokens + time_embedding + modality[0]
                state_tokens = state_tokens + time_embedding + modality[1]
                text_token = self.text_projection(instruction).unsqueeze(1) + modality[2]
                observations = torch.cat((video_tokens, state_tokens, text_token), dim=1)
                query = self.latent_queries.expand(len(video), -1, -1)
                attended, _ = self.cross_attention(
                    query, observations, observations, need_weights=False
                )
                latent = self.attention_norm(query + attended)
                latent = self.output_norm(latent + self.feed_forward(latent))
                shared = latent.mean(dim=1)
                return {
                    "decision": self.decision_head(shared),
                    "continuous_action": self.action_head(shared),
                    "future_state": self.future_state_head(shared),
                    "future_video": self.future_video_head(shared),
                }

        return Model


def _prediction_metrics(torch, model, tensors, targets, batch_size=128):
    model.eval()
    chunks = {
        name: [] for name in ("decision", "continuous_action", "future_state", "future_video")
    }
    with torch.inference_mode():
        for start in range(0, len(targets["labels"]), batch_size):
            end = start + batch_size
            output = model(*(tensor[start:end] for tensor in tensors))
            for name, values in output.items():
                chunks[name].append(values.float().cpu().numpy())
    values = {name: np.concatenate(items) for name, items in chunks.items()}
    probabilities = torch.softmax(torch.from_numpy(values["decision"]), dim=-1).numpy()
    metrics = decision_metrics(targets["labels"], probabilities)
    for name, target in (
        ("continuous_action", targets["continuous_action"]),
        ("future_state", targets["future_state"]),
        ("future_video", targets["future_video"]),
    ):
        metrics[name + "_mse"] = float(np.mean((values[name] - target) ** 2))
    return metrics, probabilities, values


def _fit_normalized_data(data):
    train = data["train_mask"]
    video_mean, video_std = _fit_normalizer(data["video"][train], axis=(0, 1))
    state_mean, state_std = _fit_normalizer(data["state"][train], axis=(0, 1))
    text_mean, text_std = _fit_normalizer(data["instruction"][train], axis=(0,))
    action_raw = data["action"][..., ACTION_DIMENSIONS]
    action_mean, action_std = _fit_normalizer(action_raw[train], axis=(0,))
    future_state_raw = data["future_state"][train]
    future_state_mean = future_state_raw.mean(axis=0).astype(np.float32)
    future_state_std = future_state_raw.std(axis=0).astype(np.float32)
    active_state_dims = np.flatnonzero(future_state_std >= 1e-4)
    if len(active_state_dims) == 0:
        raise ValueError("future state targets contain no varying dimensions")
    future_state_mean = future_state_mean[active_state_dims]
    future_state_std = future_state_std[active_state_dims]
    future_state_std[future_state_std < 1e-5] = 1.0
    future_video_mean, future_video_std = _fit_normalizer(data["future_video"][train], axis=(0,))
    video = _normalize(data["video"], video_mean, video_std)
    state = _normalize(data["state"], state_mean, state_std)
    instruction = _normalize(data["instruction"], text_mean, text_std)
    continuous_action = _normalize(action_raw, action_mean, action_std)
    future_state = _normalize(
        data["future_state"][:, active_state_dims], future_state_mean, future_state_std
    )
    future_video = _normalize(data["future_video"], future_video_mean, future_video_std)
    means_stds = {
        "video_mean": video_mean,
        "video_std": video_std,
        "state_mean": state_mean,
        "state_std": state_std,
        "instruction_mean": text_mean,
        "instruction_std": text_std,
        "action_mean": action_mean,
        "action_std": action_std,
        "future_state_active_dims": active_state_dims,
        "future_state_mean": future_state_mean,
        "future_state_std": future_state_std,
        "future_video_mean": future_video_mean,
        "future_video_std": future_video_std,
    }
    return video, state, instruction, continuous_action, future_state, future_video, means_stds


def fit_run(
    samples_dir: Path,
    feature_dir: Path,
    output_dir: Path,
    *,
    max_epochs: int = 100,
    patience: int = 10,
    batch_size: int = 64,
) -> dict[str, Any]:
    import torch

    from tiny_omni_decision.decision import decision_loss

    if output_dir.exists():
        raise FileExistsError(output_dir)
    if min(max_epochs, patience, batch_size) < 1:
        raise ValueError("training limits must be positive")
    data = _load_aligned_data(samples_dir, feature_dir)
    normalized = _fit_normalized_data(data)
    video, state, instruction, action, future_state, future_video, stats = normalized
    train_indices = np.flatnonzero(data["train_mask"])
    validation_indices = np.flatnonzero(data["validation_mask"])
    labels = data["labels"]
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=False, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.use_deterministic_algorithms(True)
    Model = SharedLatentMultiTask.build(torch)
    arms = ("action_only", "action_plus_future_prediction")
    results = {}
    all_predictions = {}
    start = time.perf_counter()
    started_utc = datetime.now(UTC).isoformat()
    for arm_index, arm in enumerate(arms):
        torch.manual_seed(SEED)
        model = Model(future_state_size=future_state.shape[1])
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        train_tensors = tuple(
            torch.from_numpy(value[train_indices]) for value in (video, state, instruction)
        )
        train_targets = {
            "labels": torch.from_numpy(labels[train_indices]),
            "continuous_action": torch.from_numpy(action[train_indices]),
            "future_state": torch.from_numpy(future_state[train_indices]),
            "future_video": torch.from_numpy(future_video[train_indices]),
        }
        history = []
        best_state = None
        best_nll = math.inf
        best_epoch = 0
        best_probabilities = None
        stale_epochs = 0
        for epoch in range(1, max_epochs + 1):
            model.train()
            generator = torch.Generator(device="cpu").manual_seed(SEED + epoch + arm_index * 10_000)
            permutation = torch.randperm(len(train_indices), generator=generator)
            loss_values = []
            for start_index in range(0, len(train_indices), batch_size):
                batch = permutation[start_index : start_index + batch_size]
                output = model(*(tensor[batch] for tensor in train_tensors))
                decision, ce, brier = decision_loss(
                    output["decision"], train_targets["labels"][batch], brier_weight=0.2
                )
                action_loss = torch.mean(
                    (output["continuous_action"] - train_targets["continuous_action"][batch]) ** 2
                )
                state_loss = torch.mean(
                    (output["future_state"] - train_targets["future_state"][batch]) ** 2
                )
                video_loss = torch.mean(
                    (output["future_video"] - train_targets["future_video"][batch]) ** 2
                )
                if arm == "action_only":
                    total_loss = decision
                else:
                    total_loss = decision + sum(
                        AUXILIARY_WEIGHTS[key] * loss
                        for key, loss in (
                            ("continuous_action_mse", action_loss),
                            ("future_state_mse", state_loss),
                            ("future_video_latent_mse", video_loss),
                        )
                    )
                if not torch.isfinite(total_loss):
                    raise FloatingPointError(f"non-finite loss in {arm} epoch {epoch}")
                optimizer.zero_grad(set_to_none=True)
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                loss_values.append(
                    {
                        "total": float(total_loss.detach()),
                        "decision": float(decision.detach()),
                        "cross_entropy": float(ce.detach()),
                        "brier": float(brier.detach()),
                        "continuous_action_mse": float(action_loss.detach()),
                        "future_state_mse": float(state_loss.detach()),
                        "future_video_latent_mse": float(video_loss.detach()),
                    }
                )
            train_metrics, _, _ = _prediction_metrics(
                torch,
                model,
                tuple(
                    torch.from_numpy(value[train_indices]) for value in (video, state, instruction)
                ),
                {
                    "labels": labels[train_indices],
                    "continuous_action": action[train_indices],
                    "future_state": future_state[train_indices],
                    "future_video": future_video[train_indices],
                },
            )
            val_metrics, val_probs, _ = _prediction_metrics(
                torch,
                model,
                tuple(
                    torch.from_numpy(value[validation_indices])
                    for value in (video, state, instruction)
                ),
                {
                    "labels": labels[validation_indices],
                    "continuous_action": action[validation_indices],
                    "future_state": future_state[validation_indices],
                    "future_video": future_video[validation_indices],
                },
            )
            history.append(
                {
                    "epoch": epoch,
                    "train_loss_components_mean": {
                        key: float(np.mean([item[key] for item in loss_values]))
                        for key in loss_values[0]
                    },
                    "train_metrics": train_metrics,
                    "validation_metrics": val_metrics,
                }
            )
            if val_metrics["nll"] < best_nll - 1e-4:
                best_nll = val_metrics["nll"]
                best_epoch = epoch
                best_state = {
                    key: value.detach().clone() for key, value in model.state_dict().items()
                }
                best_probabilities = val_probs.copy()
                stale_epochs = 0
            else:
                stale_epochs += 1
            if stale_epochs >= patience:
                break
        if best_state is None or best_probabilities is None:
            raise RuntimeError(f"no selected checkpoint for {arm}")
        model.load_state_dict(best_state, strict=True)
        validation_targets = {
            "labels": labels[validation_indices],
            "continuous_action": action[validation_indices],
            "future_state": future_state[validation_indices],
            "future_video": future_video[validation_indices],
        }
        train_metrics, _, _ = _prediction_metrics(
            torch,
            model,
            tuple(torch.from_numpy(value[train_indices]) for value in (video, state, instruction)),
            {
                "labels": labels[train_indices],
                "continuous_action": action[train_indices],
                "future_state": future_state[train_indices],
                "future_video": future_video[train_indices],
            },
        )
        val_metrics, val_probs, _ = _prediction_metrics(
            torch,
            model,
            tuple(
                torch.from_numpy(value[validation_indices]) for value in (video, state, instruction)
            ),
            validation_targets,
        )
        all_predictions[arm] = val_probs
        arm_dir = output_dir / arm
        arm_dir.mkdir()
        checkpoint_path = arm_dir / "best.pt"
        torch.save(
            {
                "state_dict": best_state,
                "arm": arm,
                "best_epoch": best_epoch,
                "parameter_count": parameter_count,
                "seed": SEED,
                "auxiliary_loss_weights": AUXILIARY_WEIGHTS if arm != "action_only" else {},
            },
            checkpoint_path,
        )
        reloaded_state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        reloaded_model = Model(future_state_size=future_state.shape[1])
        reloaded_model.load_state_dict(reloaded_state["state_dict"], strict=True)
        _, reloaded_probabilities, _ = _prediction_metrics(
            torch,
            reloaded_model,
            tuple(
                torch.from_numpy(value[validation_indices]) for value in (video, state, instruction)
            ),
            validation_targets,
        )
        reload_max_difference = float(np.max(np.abs(reloaded_probabilities - val_probs)))
        if reload_max_difference > 1e-7:
            raise RuntimeError("reloaded checkpoint changed validation probabilities")
        (arm_dir / "training-history.jsonl").write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in history),
            encoding="utf-8",
        )
        prediction_rows = []
        for offset, selected_index in enumerate(validation_indices):
            row = data["records"][selected_index]
            probabilities = val_probs[offset].tolist()
            prediction_rows.append(
                {
                    "sample_id": row["sample_id"],
                    "scene_group": row["scene_group"],
                    "gold_option_id": OPTION_IDS[int(labels[selected_index])],
                    "predicted_option_id": OPTION_IDS[int(np.argmax(probabilities))],
                    "probabilities": dict(zip(OPTION_IDS, probabilities, strict=True)),
                }
            )
        (arm_dir / "validation-predictions.jsonl").write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in prediction_rows),
            encoding="utf-8",
        )
        results[arm] = {
            "parameter_count": parameter_count,
            "selected_epoch": best_epoch,
            "completed_epochs": len(history),
            "train_metrics": train_metrics,
            "validation_metrics": val_metrics,
            "reload_max_probability_abs_difference": reload_max_difference,
            "history": history,
        }

    # Fixed persistence controls for the two predictive targets.
    current_state = data["state"][validation_indices, -1]
    current_video = data["video"][validation_indices, -1]
    future_state_active = stats["future_state_active_dims"]
    current_state_selected = current_state[:, future_state_active]
    state_persistence = _normalize(
        current_state_selected,
        stats["future_state_mean"],
        stats["future_state_std"],
    )
    video_persistence = _normalize(
        current_video,
        stats["future_video_mean"],
        stats["future_video_std"],
    )
    state_persistence_mse = float(
        np.mean((state_persistence - future_state[validation_indices]) ** 2)
    )
    video_persistence_mse = float(
        np.mean((video_persistence - future_video[validation_indices]) ** 2)
    )
    validation_groups = {data["records"][i]["scene_group"] for i in validation_indices}
    train_groups = {data["records"][i]["scene_group"] for i in train_indices}
    group_ids = [data["records"][i]["scene_group"] for i in validation_indices]
    bootstrap = _group_bootstrap_difference(
        labels[validation_indices],
        all_predictions["action_plus_future_prediction"],
        all_predictions["action_only"],
        group_ids,
        repetitions=2_000,
        seed=SEED,
    )
    metadata = {
        "schema_version": 1,
        "status": "completed",
        "started_utc": started_utc,
        "completed_utc": datetime.now(UTC).isoformat(),
        "elapsed_seconds": time.perf_counter() - start,
        "device": "cpu",
        "gpu_used": False,
        "source_commit": data["source_commit"],
        "sample_config_sha256": data["sample_config_sha256"],
        "feature_cache_sha256": data["feature_cache_sha256"],
        "feature_records_sha256": data["feature_records_sha256"],
        "seed": SEED,
        "scene_split_hash": EXPECTED_SPLIT_HASH,
        "samples": {
            "train": len(train_indices),
            "validation": len(validation_indices),
            "train_scenes": len(train_groups),
            "validation_scenes": len(validation_groups),
            "future_video_target_coverage_before_filter": data["future_video_target_coverage"],
        },
        "feature_normalization": "per-feature train-only mean/std; std below 1e-5 set to one",
        "future_state_active_dimensions": future_state_active.tolist(),
        "action_regression_dimensions": list(ACTION_DIMENSIONS),
        "architecture": {
            "temporal_encoders": "separate unidirectional LSTM over 4 video and 4 state tokens",
            "shared_core": (
                "two learned latent queries cross-attend to 9 modality/time tokens; residual MLP"
            ),
            "outputs": [
                "3-way action Decision",
                "continuous action[5:11]",
                "future state",
                "future DINO latent",
            ],
        },
        "training": {
            "optimizer": "AdamW(lr=0.001, weight_decay=0.0001)",
            "loss": (
                "CE + 0.2*Brier; MTL adds 0.2 each of standardized MSE for "
                "continuous action, future state and future DINO latent"
            ),
            "batch_size": batch_size,
            "max_epochs": max_epochs,
            "early_stopping": f"validation Decision NLL, min_delta=1e-4, patience={patience}",
            "auxiliary_weights": AUXILIARY_WEIGHTS,
        },
        "arms": results,
        "persistence_baselines": {
            "future_state_standardized_mse": state_persistence_mse,
            "future_video_latent_standardized_mse": video_persistence_mse,
        },
        "paired_scene_bootstrap_multitask_minus_action_only": bootstrap,
        "selection_note": (
            "Validation is exposed development data and selects checkpoints; "
            "no blind inference is claimed."
        ),
        "sealed_audit_accessed": False,
        "target_human_archive_accessed": False,
    }
    config_path = output_dir / "experiment.json"
    config_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    metadata["experiment_sha256"] = sha256_file(config_path)
    (output_dir / "run-metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    result = fit_run(
        args.samples,
        args.features,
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
                    name: {
                        "selected_epoch": row["selected_epoch"],
                        "accuracy": row["validation_metrics"]["accuracy"],
                        "nll": row["validation_metrics"]["nll"],
                    }
                    for name, row in result["arms"].items()
                },
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
