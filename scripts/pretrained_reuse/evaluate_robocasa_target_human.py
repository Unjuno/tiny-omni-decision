"""One-shot action-imitation evaluation on RoboCasa held-out target kitchens."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from scripts.pretrained_reuse.fit_robocasa_multitask import _make_evaluator
from scripts.pretrained_reuse.robocasa_multitask_model import RoboCasaMultiTaskReadout

EXPECTED_SOURCE_SAMPLE_CONFIG = "46b22fe9e249b13700f7c61302f46d6b4d9f471f1b8ff33748571ab17e51d1bf"
EXPECTED_SOURCE_SAMPLE_RECORDS = "23e0eab66898744ca3a1765f68c0813d0d24e0b30feabcafa7ee36673e8e063d"
EXPECTED_TARGET_SAMPLE_CONFIG = "f7b4ca30c664b16ce025ea335c69a384e65f11461469bf26cde69d8e2043669d"
EXPECTED_TARGET_SAMPLE_RECORDS = "82523e12d17440bad070f563136d7bf97845d0e1b31dc64e06d6cbb0291db743"
EXPECTED_TARGET_SAMPLE_ORDER = "3d25157a3d21c6c292484c3da42582ff97830cd76ebaf054ac4f65189629f724"
EXPECTED_TARGET_FEATURES = "a7f6fe277808b142c86e4c450807c88ea1715f9a13ecde47f1e155fde08bd7e3"
EXPECTED_DINO_SHA256 = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
EXPECTED_TEXT_SHA256 = "cf1e4e2d420c664973037c3c73125d7a8fc69952495093ef8f50596f8943a433"
EXPECTED_TRAIN_RUNNER_SHA256 = "e578a49f4e36560f40d2171c2817c93df6ca10be70550ade1a4db7629e669cf6"
EXPECTED_MODEL_SOURCE_SHA256 = "12ecefd0875aa2d35c1347910082b39381644be4bbd59ea06ca9672c0de09449"
EXPECTED_CHECKPOINTS = {
    "cross_attention_multitask": "790184eaf6191541f0630ac9bb3cf08bff71b82c10fea36c37d82f9f9ffeae24",
    "cross_attention_action_only": (
        "123b8ebdea101c5a2223c7758433342866bdfd38fe6b30a76dec829d4f96967f"
    ),
}
EXPECTED_SOURCE_COMMIT = "00de4c3987055bd88c52c851bcb28c7a43a0c87b"
EXPECTED_SOURCE_SPLIT = "439eede7bc72f36dd08bdb81da30a50284f18cc535f152dafc82602127797228"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def regression_metrics(
    truth: np.ndarray,
    prediction: np.ndarray,
    train_mean: np.ndarray,
    train_std: np.ndarray,
) -> dict:
    truth = np.asarray(truth, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    train_mean = np.asarray(train_mean, dtype=np.float64)
    train_std = np.asarray(train_std, dtype=np.float64)
    if truth.shape != prediction.shape or truth.ndim != 2:
        raise ValueError("truth and prediction must share a [samples, dimensions] shape")
    if train_mean.shape != (truth.shape[1],) or train_std.shape != train_mean.shape:
        raise ValueError("train-only normalization shape differs from the targets")
    if not all(np.isfinite(values).all() for values in (truth, prediction, train_mean, train_std)):
        raise ValueError("metrics received non-finite values")
    error = prediction - truth
    normalized_error = error / np.maximum(train_std, 1e-6)
    return {
        "count": int(truth.shape[0]),
        "dimensions": int(truth.shape[1]),
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.square(error).mean())),
        "normalized_mae": float(np.abs(normalized_error).mean()),
        "mae_by_dimension": np.abs(error).mean(axis=0).tolist(),
        "rmse_by_dimension": np.sqrt(np.square(error).mean(axis=0)).tolist(),
        "normalized_mae_by_dimension": np.abs(normalized_error).mean(axis=0).tolist(),
    }


def paired_scene_bootstrap(
    full_by_scene: dict[str, float],
    control_by_scene: dict[str, float],
    *,
    replicates: int = 10_000,
    seed: int = 17,
) -> dict:
    if not full_by_scene or set(full_by_scene) != set(control_by_scene):
        raise ValueError("paired scene bootstrap requires matching non-empty scene keys")
    if replicates < 1:
        raise ValueError("replicates must be positive")
    scenes = sorted(full_by_scene)
    full = np.asarray([full_by_scene[name] for name in scenes], dtype=np.float64)
    control = np.asarray([control_by_scene[name] for name in scenes], dtype=np.float64)
    if not np.isfinite(full).all() or not np.isfinite(control).all():
        raise ValueError("scene bootstrap received non-finite values")
    differences = control - full
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(scenes), size=(replicates, len(scenes)))
    samples = differences[indices].mean(axis=1)
    return {
        "scene_group_count": len(scenes),
        "replicates": replicates,
        "seed": seed,
        "contrast": "control_mae_minus_full_mae; positive favors full inputs",
        "mean_scene_difference": float(differences.mean()),
        "percentile_95_interval": [
            float(np.quantile(samples, 0.025)),
            float(np.quantile(samples, 0.975)),
        ],
        "scene_differences": {
            name: float(value) for name, value in zip(scenes, differences, strict=True)
        },
        "interpretation": "descriptive; only ten independent scene groups",
    }


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _load_train_only_stats(pretraining_samples: Path) -> tuple[dict, dict]:
    config_path = pretraining_samples / "config.json"
    records_path = pretraining_samples / "records.jsonl"
    if sha256_file(config_path) != EXPECTED_SOURCE_SAMPLE_CONFIG:
        raise ValueError("frozen source-training sample config hash differs")
    if sha256_file(records_path) != EXPECTED_SOURCE_SAMPLE_RECORDS:
        raise ValueError("frozen source-training record hash differs")
    records = _read_jsonl(records_path)
    train_indices = np.asarray([i for i, row in enumerate(records) if row["split"] == "train"])
    if len(train_indices) != 5597:
        raise ValueError(f"unexpected source-training sample count: {len(train_indices)}")
    arrays = np.load(pretraining_samples / "targets-and-inputs.npz", allow_pickle=False)
    actions = arrays["action_targets"].astype(np.float32)
    future = arrays["future_state_targets"].astype(np.float32)
    states = arrays["state_sequences"].astype(np.float32)
    stats = {
        "action_mean": actions[train_indices].mean(axis=0),
        "action_std": np.maximum(actions[train_indices].std(axis=0), 1e-6),
        "future_mean": future[train_indices].mean(axis=0),
        "future_std": np.maximum(future[train_indices].std(axis=0), 1e-6),
        "state_mean": states[train_indices].mean(axis=(0, 1)),
        "state_std": np.maximum(states[train_indices].std(axis=(0, 1)), 1e-6),
    }
    if not all(np.isfinite(value).all() for value in stats.values()):
        raise ValueError("source train-only normalization contains non-finite values")
    return stats, {
        "source_train_count": len(train_indices),
        "source_train_records_sha256": sha256_file(records_path),
        "normalization_source": "pretraining train episodes only; all three source tasks",
        "statistics_sha256": hashlib.sha256(
            b"".join(np.asarray(stats[key], dtype="<f4").tobytes() for key in sorted(stats))
        ).hexdigest(),
    }


def _prepare_data(
    target_samples: Path,
    target_features: Path,
    pretraining_samples: Path,
    device: torch.device,
) -> tuple[dict, dict, list[dict], dict]:
    feature_result_path = target_features / "result.json"
    feature_result = json.loads(feature_result_path.read_text(encoding="utf-8"))
    if feature_result["dino_checkpoint_sha256"] != EXPECTED_DINO_SHA256:
        raise ValueError("target features used a different DINO checkpoint")
    if feature_result["text_checkpoint_sha256"] != EXPECTED_TEXT_SHA256:
        raise ValueError("target features used a different text checkpoint")
    if not feature_result["loaded_strictly"] or not feature_result["model_parameters_frozen"]:
        raise ValueError("frozen target encoders did not load strictly/frozen")
    features_path = target_features / "frozen-features.npz"
    if (
        feature_result["feature_cache_sha256"] != EXPECTED_TARGET_FEATURES
        or sha256_file(features_path) != feature_result["feature_cache_sha256"]
    ):
        raise ValueError("target feature cache hash differs from its receipt")
    feature_arrays = np.load(features_path, allow_pickle=False)
    if sha256_file(target_features / "records.jsonl") != EXPECTED_TARGET_SAMPLE_RECORDS:
        raise ValueError("frozen feature rows differ from the target sample record order")
    records = _read_jsonl(target_samples / "records.jsonl")
    inputs = np.load(target_samples / "targets-and-inputs.npz", allow_pickle=False)
    if sha256_file(target_samples / "config.json") != EXPECTED_TARGET_SAMPLE_CONFIG:
        raise ValueError("target sample config differs from the frozen one-shot protocol")
    if sha256_file(target_samples / "records.jsonl") != EXPECTED_TARGET_SAMPLE_RECORDS:
        raise ValueError("target sample record order differs from the frozen one-shot protocol")
    sample_order_hash = hashlib.sha256(
        "\n".join(row["sample_id"] for row in records).encode("utf-8")
    ).hexdigest()
    if sample_order_hash != EXPECTED_TARGET_SAMPLE_ORDER:
        raise ValueError("target sample ID order differs from the frozen one-shot protocol")
    if (
        len(records) != feature_result["sample_count"]
        or len(records) != len(inputs["action_targets"])
        or len(records) != 4825
    ):
        raise ValueError("target records, labels, and feature cache counts differ")
    sample_ids = [row["sample_id"] for row in records]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("target sample IDs are not unique")
    if any(row["split"] != "target" for row in records):
        raise ValueError("target evaluation received a non-target row")
    episode_scenes: dict[int, set[str]] = {}
    for row in records:
        episode_scenes.setdefault(int(row["episode_index"]), set()).add(row["scene_group"])
    if set(episode_scenes) != set(range(502)) or any(
        len(scene_ids) != 1 for scene_ids in episode_scenes.values()
    ):
        raise ValueError("target records do not cover each episode in exactly one scene")
    if len({next(iter(scene_ids)) for scene_ids in episode_scenes.values()}) != 10:
        raise ValueError("target records do not cover the ten audited scene groups")
    if len({row["instruction"] for row in records}) != 105:
        raise ValueError("target records differ from the frozen instruction roster")
    action = inputs["action_targets"].astype(np.float32)
    future = inputs["future_state_targets"].astype(np.float32)
    states = inputs["state_sequences"].astype(np.float32)
    if action.shape != (4825, 12) or future.shape != (4825, 16):
        raise ValueError("target action/future labels differ from the frozen output schema")
    if states.shape != (4825, 4, 16):
        raise ValueError("target state history differs from the frozen four-frame input schema")
    if not all(np.isfinite(values).all() for values in (action, future, states)):
        raise ValueError("target labels or state features contain non-finite values")
    if not all(np.isfinite(values).all() for values in feature_arrays.values()):
        raise ValueError("target frozen features contain non-finite values")
    video = feature_arrays["unique_video_features"]
    frame_ids = feature_arrays["sample_video_feature_ids"]
    text = feature_arrays["text_features"]
    text_ids = feature_arrays["sample_text_feature_ids"]
    if video.shape != (6331, 768) or frame_ids.shape != (4825, 4):
        raise ValueError("target video feature shapes differ from the frozen extraction")
    if text.shape != (105, 384) or text_ids.shape != (4825,):
        raise ValueError("target instruction feature shapes differ from the frozen extraction")
    if frame_ids.min() < 0 or frame_ids.max() >= len(video):
        raise ValueError("target sample references a missing video feature")
    if text_ids.min() < 0 or text_ids.max() >= len(text):
        raise ValueError("target sample references a missing instruction feature")
    stats, stats_receipt = _load_train_only_stats(pretraining_samples)
    normalized_states = (states - stats["state_mean"]) / stats["state_std"]
    device_data = {
        "unique_video_features": torch.as_tensor(video.astype(np.float32), device=device),
        "sample_video_feature_ids": torch.as_tensor(frame_ids.astype(np.int64), device=device),
        "text_features": torch.as_tensor(text.astype(np.float32), device=device),
        "sample_text_feature_ids": torch.as_tensor(text_ids.astype(np.int64), device=device),
        "state_sequences": torch.as_tensor(normalized_states, device=device),
        "action_targets": torch.as_tensor(action, device=device),
        "future_state_targets": torch.as_tensor(future, device=device),
        "stage_labels": torch.as_tensor(inputs["stage_ids"].astype(np.int64), device=device),
    }
    tensor_stats = {
        "action_mean": torch.as_tensor(stats["action_mean"], device=device),
        "action_std": torch.as_tensor(stats["action_std"], device=device),
        "future_mean": torch.as_tensor(stats["future_mean"], device=device),
        "future_std": torch.as_tensor(stats["future_std"], device=device),
        "action_mean_np": stats["action_mean"],
        "action_std_np": stats["action_std"],
        "future_mean_np": stats["future_mean"],
        "future_std_np": stats["future_std"],
    }
    return device_data, tensor_stats, records, stats_receipt


def _score_arm(
    *,
    name: str,
    checkpoint_path: Path,
    checkpoint_receipt: dict,
    data: dict,
    stats: dict,
    records: list[dict],
    device: torch.device,
    batch_size: int,
) -> tuple[dict, dict[str, dict], dict[str, dict]]:
    checkpoint_hash = sha256_file(checkpoint_path)
    if checkpoint_hash != EXPECTED_CHECKPOINTS[name]:
        raise ValueError(f"frozen checkpoint hash mismatch for {name}")
    if checkpoint_receipt.get("best_checkpoint_sha256") != checkpoint_hash:
        raise ValueError(f"checkpoint receipt mismatch for {name}")
    if not checkpoint_receipt.get("best_checkpoint_reload_exact"):
        raise ValueError(f"source run did not prove exact best-checkpoint reload for {name}")
    if not checkpoint_receipt.get("best_validation_metrics"):
        raise ValueError(f"source validation receipt is incomplete for {name}")

    model = RoboCasaMultiTaskReadout(stage_classes=4, fusion="cross_attention").to(device)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model.eval().requires_grad_(False)
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    if trainable != 0:
        raise AssertionError("inference model unexpectedly has trainable parameters")

    tensor_batch, evaluate = _make_evaluator(
        data,
        stats,
        records,
        ["done", "place", "pick", "execute"],
        device,
        batch_size,
    )
    indices = np.arange(len(records), dtype=np.int64)
    started = time.perf_counter()
    controls = ["none"] if name == "cross_attention_action_only" else [
        "none", "zero_video", "zero_state", "zero_text"
    ]
    scored: dict[str, dict] = {}
    predictions: dict[str, dict] = {}
    for control in controls:
        metrics, predicted, target = evaluate(model, indices, control=control)
        pred_action = predicted["action"] * stats["action_std_np"] + stats["action_mean_np"]
        true_action = data["action_targets"].detach().cpu().numpy()
        if not np.isfinite(pred_action).all():
            raise ValueError(f"non-finite prediction in {name}/{control}")
        control_metrics = {
            "action": regression_metrics(
                true_action, pred_action, stats["action_mean_np"], stats["action_std_np"]
            ),
            "source_fit_validation_metrics": checkpoint_receipt["best_validation_metrics"],
            "source_fit_best_epoch": checkpoint_receipt["best_epoch"],
        }
        if name == "cross_attention_multitask":
            pred_future = (
                predicted["future_state"] * stats["future_std_np"] + stats["future_mean_np"]
            )
            true_future = data["future_state_targets"].detach().cpu().numpy()
            if not np.isfinite(pred_future).all():
                raise ValueError(f"non-finite future-state prediction in {name}/{control}")
            control_metrics["future_state"] = regression_metrics(
                true_future, pred_future, stats["future_mean_np"], stats["future_std_np"]
            )
        scored[control] = control_metrics
        predictions[control] = {
            "action_target": true_action,
            "action_prediction": pred_action,
            "action_normalized_target": target["action"],
            "action_normalized_prediction": predicted["action"],
        }
        if name == "cross_attention_multitask":
            predictions[control]["future_state_target"] = true_future
            predictions[control]["future_state_prediction"] = pred_future
    scored["inference_seconds"] = time.perf_counter() - started
    return scored, predictions, {"checkpoint_sha256": checkpoint_hash, "trainable_parameters": 0}


def _aggregate_groups(
    records: list[dict], prediction: dict[str, np.ndarray], stats: dict
) -> tuple[list[dict], list[dict]]:
    def to_numpy(value: np.ndarray | torch.Tensor) -> np.ndarray:
        return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)

    groups: dict[str, list[int]] = {}
    episodes: dict[tuple[str, int], list[int]] = {}
    for index, row in enumerate(records):
        groups.setdefault(row["scene_group"], []).append(index)
        episodes.setdefault((row["scene_group"], int(row["episode_index"])), []).append(index)

    def summarize(indices: list[int], identity: dict) -> dict:
        ids = np.asarray(indices, dtype=np.int64)
        action = regression_metrics(
            prediction["action_target"][ids],
            prediction["action_prediction"][ids],
            to_numpy(stats["action_mean"]),
            to_numpy(stats["action_std"]),
        )
        result = {**identity, "sample_count": len(ids), "action": action}
        if "future_state_target" in prediction:
            result["future_state"] = regression_metrics(
                prediction["future_state_target"][ids],
                prediction["future_state_prediction"][ids],
                to_numpy(stats["future_mean"]),
                to_numpy(stats["future_std"]),
            )
        return result

    by_scene = [
        summarize(indices, {"scene_group": scene})
        for scene, indices in sorted(groups.items())
    ]
    by_episode = [
        summarize(indices, {"scene_group": scene, "episode_index": episode})
        for (scene, episode), indices in sorted(episodes.items())
    ]
    return by_scene, by_episode


def evaluate_target_once(
    target_samples: Path,
    target_features: Path,
    target_audit: Path,
    pretraining_samples: Path,
    source_run: Path,
    output_dir: Path,
    *,
    device_name: str = "cuda",
    batch_size: int = 64,
) -> dict:
    if output_dir.exists():
        raise FileExistsError(output_dir)
    audit = json.loads(target_audit.read_text(encoding="utf-8"))
    if audit.get("status") != "metadata_verified_before_features":
        raise ValueError("target metadata audit is not in the expected pre-inference state")
    if audit.get("computed_archive_sha256") is None or audit.get("archive_gate_status") != "pass":
        raise ValueError("target archive integrity gate is not recorded as passed")
    target_config = json.loads((target_samples / "config.json").read_text(encoding="utf-8"))
    feature_result = json.loads((target_features / "result.json").read_text(encoding="utf-8"))
    if (
        target_config["archive_sha256"]["PickPlaceCounterToCabinet"]
        != audit["computed_archive_sha256"]
    ):
        raise ValueError("target samples and archive audit do not refer to the same archive")
    if feature_result["source_samples_config_sha256"] != sha256_file(
        target_samples / "config.json"
    ):
        raise ValueError("target features were produced from a different sample config")
    if feature_result["source_records_sha256"] != sha256_file(target_samples / "records.jsonl"):
        raise ValueError("target features were produced from a different record order")
    if (
        sha256_file(target_features / "frozen-features.npz")
        != feature_result["feature_cache_sha256"]
    ):
        raise ValueError("target feature cache changed after extraction")

    run_config_path = source_run / "config.json"
    run_config = json.loads(run_config_path.read_text(encoding="utf-8"))
    if run_config.get("source_commit") != EXPECTED_SOURCE_COMMIT:
        raise ValueError("source run commit differs from the audited training run")
    if run_config.get("runner_sha256") != EXPECTED_TRAIN_RUNNER_SHA256:
        raise ValueError("source training runner hash differs from the selected run")
    if run_config.get("model_source_sha256") != EXPECTED_MODEL_SOURCE_SHA256:
        raise ValueError("source model implementation hash differs from the selected run")
    if sha256_file(Path(__file__).with_name("fit_robocasa_multitask.py")) != (
        EXPECTED_TRAIN_RUNNER_SHA256
    ):
        raise ValueError("evaluation helper differs from the audited training runner")
    if sha256_file(Path(__file__).with_name("robocasa_multitask_model.py")) != (
        EXPECTED_MODEL_SOURCE_SHA256
    ):
        raise ValueError("model implementation differs from the selected checkpoint")
    if run_config.get("seed") != 17 or run_config.get("split_hash") != EXPECTED_SOURCE_SPLIT:
        raise ValueError("source run seed or scene split differs from frozen values")
    if run_config.get("frozen_encoders", {}).get("dinov2_small_sha256") != EXPECTED_DINO_SHA256:
        raise ValueError("source run used a different DINO checkpoint")
    if run_config.get("frozen_encoders", {}).get("minilm_l3_sha256") != EXPECTED_TEXT_SHA256:
        raise ValueError("source run used a different text checkpoint")
    if run_config.get("selector") != "minimum validation macro-task normalized action SmoothL1":
        raise ValueError("source run model-selection rule differs from the recorded rule")

    if audit["target_metadata"].get("episode_count") != 502:
        raise ValueError("target audit episode count differs from the frozen 502-episode roster")
    if audit["target_metadata"].get("scene_group_count") != 10:
        raise ValueError("target audit scene count differs from the frozen ten-scene roster")

    torch.set_num_threads(2)
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started_utc = datetime.now(UTC)
    started = time.perf_counter()
    data, tensor_stats, records, normalization_receipt = _prepare_data(
        target_samples, target_features, pretraining_samples, device
    )
    source_results = {}
    predictions_by_arm = {}
    checkpoint_receipts = {}
    per_scene = {}
    per_episode = {}
    for name in ("cross_attention_multitask", "cross_attention_action_only"):
        arm_dir = source_run / name
        checkpoint_path = arm_dir / "best.pt"
        checkpoint_receipt = json.loads((arm_dir / "result.json").read_text(encoding="utf-8"))
        scored, predictions, checkpoint_info = _score_arm(
            name=name,
            checkpoint_path=checkpoint_path,
            checkpoint_receipt=checkpoint_receipt,
            data=data,
            stats=tensor_stats,
            records=records,
            device=device,
            batch_size=batch_size,
        )
        source_results[name] = scored
        checkpoint_receipts[name] = checkpoint_info
        full_prediction = predictions["none"]
        predictions_by_arm[name] = full_prediction
        scene_rows, episode_rows = _aggregate_groups(records, full_prediction, tensor_stats)
        per_scene[name] = scene_rows
        per_episode[name] = episode_rows

        if name == "cross_attention_multitask":
            for control in ("zero_video", "zero_state", "zero_text"):
                scene_rows, _ = _aggregate_groups(records, predictions[control], tensor_stats)
                full = {row["scene_group"]: row["action"]["mae"] for row in per_scene[name]}
                changed = {row["scene_group"]: row["action"]["mae"] for row in scene_rows}
                source_results[name][control]["scene_macro_paired_bootstrap"] = (
                    paired_scene_bootstrap(full, changed)
                )

    output_dir.mkdir(parents=True)
    predictions_path = output_dir / "target-predictions.jsonl"
    with predictions_path.open("w", encoding="utf-8") as stream:
        multi_predictions = predictions_by_arm["cross_attention_multitask"]
        action_predictions = predictions_by_arm["cross_attention_action_only"]
        for index, row in enumerate(records):
            item = {
                "sample_id": row["sample_id"],
                "scene_group": row["scene_group"],
                "episode_index": int(row["episode_index"]),
                "query_frame_index": int(row["query_frame_index"]),
                "action_target": multi_predictions["action_target"][index].tolist(),
                "cross_attention_multitask_action_prediction": multi_predictions[
                    "action_prediction"
                ][index].tolist(),
                "cross_attention_action_only_action_prediction": action_predictions[
                    "action_prediction"
                ][index].tolist(),
                "future_state_target": multi_predictions["future_state_target"][index].tolist(),
                "cross_attention_multitask_future_state_prediction": multi_predictions[
                    "future_state_prediction"
                ][index].tolist(),
            }
            stream.write(json.dumps(item, sort_keys=True) + "\n")
    scene_path = output_dir / "metrics-by-scene.json"
    episode_path = output_dir / "metrics-by-episode.jsonl"
    scene_path.write_text(json.dumps(per_scene, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with episode_path.open("w", encoding="utf-8") as stream:
        for name, rows in per_episode.items():
            for row in rows:
                stream.write(json.dumps({"model": name, **row}, sort_keys=True) + "\n")

    result = {
        "schema_version": 1,
        "status": "completed_fixed_target_evaluation",
        "protocol": "robocasa-target-human-one-shot-20261130",
        "evaluation_type": (
            "task-specific action-imitation generalization; not option-choice Decision quality"
        ),
        "source_training_run_config_sha256": sha256_file(run_config_path),
        "source_training_run_config": run_config,
        "source_samples_config_sha256": sha256_file(pretraining_samples / "config.json"),
        "source_samples_records_sha256": sha256_file(pretraining_samples / "records.jsonl"),
        "target_audit_sha256": sha256_file(target_audit),
        "target_samples_config_sha256": sha256_file(target_samples / "config.json"),
        "target_samples_records_sha256": sha256_file(target_samples / "records.jsonl"),
        "target_feature_receipt_sha256": sha256_file(target_features / "result.json"),
        "target_feature_cache_sha256": feature_result["feature_cache_sha256"],
        "target_episode_count": audit["target_metadata"]["episode_count"],
        "target_scene_group_count": audit["target_metadata"]["scene_group_count"],
        "target_sample_count": len(records),
        "publisher_described_episode_count": audit["target_metadata"][
            "publisher_described_episode_count"
        ],
        "publisher_count_deviation": audit["target_metadata"]["publisher_count_deviation"],
        "target_action_results": source_results,
        "target_metrics_by_scene": per_scene,
        "checkpoint_receipts": checkpoint_receipts,
        "normalization_receipt": normalization_receipt,
        "predeclared_controls": ["zero_video", "zero_state", "zero_text"],
        "target_metrics_are_not_used_for_checkpoint_or_configuration_selection": True,
        "target_calibration_or_training": False,
        "quality_claim_scope": (
            "one RoboCasa atomic task, 10 target scenes, 502 human teleoperation episodes"
        ),
        "decision_probability_metrics": None,
        "target_predictions_sha256": sha256_file(predictions_path),
        "metrics_by_scene_sha256": sha256_file(scene_path),
        "metrics_by_episode_sha256": sha256_file(episode_path),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "peak_vram_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
        "elapsed_seconds": time.perf_counter() - started,
        "python": platform.python_version(),
        "package_versions": {
            name: importlib.metadata.version(name)
            for name in ("torch", "numpy", "transformers", "Pillow", "av")
        },
        "started_utc": started_utc.isoformat(),
        "finished_utc": datetime.now(UTC).isoformat(),
    }
    (output_dir / "result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-samples", type=Path, required=True)
    parser.add_argument("--target-features", type=Path, required=True)
    parser.add_argument("--target-audit", type=Path, required=True)
    parser.add_argument("--pretraining-samples", type=Path, required=True)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    result = evaluate_target_once(
        args.target_samples,
        args.target_features,
        args.target_audit,
        args.pretraining_samples,
        args.source_run,
        args.output,
        device_name=args.device,
        batch_size=args.batch_size,
    )
    summary = {
        key: result[key]
        for key in (
            "status",
            "target_episode_count",
            "target_scene_group_count",
            "target_sample_count",
            "elapsed_seconds",
            "peak_vram_bytes",
        )
    }
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
