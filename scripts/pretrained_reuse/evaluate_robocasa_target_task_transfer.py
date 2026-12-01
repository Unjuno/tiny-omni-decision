"""Run fixed, task-separated inference on frozen RoboCasa human targets."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from scripts.pretrained_reuse.robocasa_target_metrics import (
    regression_metrics,
)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _sample_order_hash(records: list[dict]) -> str:
    return hashlib.sha256(
        "\n".join(row["sample_id"] for row in records).encode("utf-8")
    ).hexdigest()


def validate_transfer_rows(records: list[dict], sample_count: int) -> dict[str, dict[str, int]]:
    if len(records) != sample_count or not records:
        raise ValueError("target record count does not match the prepared sample arrays")
    sample_ids = [row["sample_id"] for row in records]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("target sample IDs are not unique")
    if any(row.get("split") != "target" for row in records):
        raise ValueError("evaluation contains a non-target row")
    by_task: dict[str, dict[int, str]] = {}
    for row in records:
        task = str(row["task"])
        episode_index = int(row["episode_index"])
        scenes = by_task.setdefault(task, {})
        previous = scenes.setdefault(episode_index, str(row["scene_group"]))
        if previous != row["scene_group"]:
            raise ValueError(f"one episode crosses scene groups: {task}/{episode_index}")
    return {
        task: {
            "episode_count": len(episodes),
            "scene_group_count": len(set(episodes.values())),
            "sample_count": sum(row["task"] == task for row in records),
        }
        for task, episodes in sorted(by_task.items())
    }


def _prepare_transfer_data(
    samples_dir: Path,
    feature_dir: Path,
    preflight_dir: Path,
    pretraining_samples: Path,
    device: Any,
) -> tuple[dict, dict, list[dict], dict, dict]:
    import torch

    from scripts.pretrained_reuse.evaluate_robocasa_target_human import (
        EXPECTED_DINO_SHA256,
        EXPECTED_TEXT_SHA256,
        _load_train_only_stats,
        sha256_file,
    )

    audit_path = preflight_dir / "data-integrity-audit.json"
    manifest_path = preflight_dir / "target-sample-manifest.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sample_config_path = samples_dir / "config.json"
    sample_records_path = samples_dir / "records.jsonl"
    sample_config = json.loads(sample_config_path.read_text(encoding="utf-8"))
    feature_receipt = json.loads((feature_dir / "result.json").read_text(encoding="utf-8"))

    if audit.get("status") != "metadata_and_exact_media_overlap_gates_passed_before_features":
        raise ValueError("target data integrity audit did not pass before features")
    if audit.get("features_or_predictions_generated") is not False:
        raise ValueError("preflight audit unexpectedly includes model outputs")
    if sha256_file(manifest_path) != audit.get("target_sample_manifest_sha256"):
        raise ValueError("sample manifest differs from the frozen target data audit")
    if sample_config.get("split_manifest_sha256") != audit["target_sample_manifest_sha256"]:
        raise ValueError("sample config refers to a different target manifest")
    if sample_config.get("stage_labels_included") is not False:
        raise ValueError("target-only transfer sample unexpectedly includes stage labels")
    if sha256_file(sample_config_path) != feature_receipt.get("source_samples_config_sha256"):
        raise ValueError("features were extracted from a different sample config")
    if sha256_file(sample_records_path) != feature_receipt.get("source_records_sha256"):
        raise ValueError("features were extracted from a different sample order")
    if sha256_file(feature_dir / "frozen-features.npz") != feature_receipt.get(
        "feature_cache_sha256"
    ):
        raise ValueError("frozen feature cache hash differs from its receipt")
    if feature_receipt.get("dino_checkpoint_sha256") != EXPECTED_DINO_SHA256:
        raise ValueError("target features used a different DINOv2 checkpoint")
    if feature_receipt.get("text_checkpoint_sha256") != EXPECTED_TEXT_SHA256:
        raise ValueError("target features used a different MiniLM checkpoint")
    if not feature_receipt.get("loaded_strictly") or not feature_receipt.get(
        "model_parameters_frozen"
    ):
        raise ValueError("target feature encoders did not load strictly and frozen")

    records = _read_jsonl(sample_records_path)
    inputs = np.load(samples_dir / "targets-and-inputs.npz", allow_pickle=False)
    sample_summaries = validate_transfer_rows(records, len(inputs["action_targets"]))
    if set(sample_summaries) != {row["task"] for row in manifest["archive_receipts"]}:
        raise ValueError("sample task roster differs from the frozen target manifest")
    if feature_receipt.get("sample_count") != len(records):
        raise ValueError("feature receipt sample count differs from prepared records")
    if sample_config.get("target_samples") != len(records) or sample_config.get(
        "samples"
    ) != len(records):
        raise ValueError("prepared target sample count differs from its config")
    if len(records) != len(set(row["sample_id"] for row in records)):
        raise ValueError("duplicate target sample ID")

    feature_arrays = np.load(feature_dir / "frozen-features.npz", allow_pickle=False)
    actions = inputs["action_targets"].astype(np.float32)
    future = inputs["future_state_targets"].astype(np.float32)
    states = inputs["state_sequences"].astype(np.float32)
    video = feature_arrays["unique_video_features"].astype(np.float32)
    frame_ids = feature_arrays["sample_video_feature_ids"].astype(np.int64)
    text = feature_arrays["text_features"].astype(np.float32)
    text_ids = feature_arrays["sample_text_feature_ids"].astype(np.int64)
    if actions.shape != (len(records), 12) or future.shape != (len(records), 16):
        raise ValueError("target action/future label shape differs from the frozen model")
    if states.shape != (len(records), 4, 16) or frame_ids.shape != (len(records), 4):
        raise ValueError("target temporal input shape differs from the frozen model")
    if video.ndim != 2 or video.shape[1] != 768 or text.ndim != 2 or text.shape[1] != 384:
        raise ValueError("target frozen encoder feature dimensions differ from the pinned models")
    if text_ids.shape != (len(records),):
        raise ValueError("target instruction feature IDs have the wrong shape")
    if frame_ids.min() < 0 or frame_ids.max() >= len(video):
        raise ValueError("a target sample references a missing video feature")
    if text_ids.min() < 0 or text_ids.max() >= len(text):
        raise ValueError("a target sample references a missing text feature")
    if not all(
        np.isfinite(array).all()
        for array in (actions, future, states, video, text)
    ):
        raise ValueError("target samples or frozen features contain non-finite values")

    stats, stats_receipt = _load_train_only_stats(pretraining_samples)
    normalized_states = (states - stats["state_mean"]) / stats["state_std"]
    data = {
        "unique_video_features": torch.as_tensor(video, device=device),
        "sample_video_feature_ids": torch.as_tensor(frame_ids, device=device),
        "text_features": torch.as_tensor(text, device=device),
        "sample_text_feature_ids": torch.as_tensor(text_ids, device=device),
        "state_sequences": torch.as_tensor(normalized_states, device=device),
        "action_targets": torch.as_tensor(actions, device=device),
        "future_state_targets": torch.as_tensor(future, device=device),
        "stage_labels": torch.full((len(records),), -1, dtype=torch.long, device=device),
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
    provenance = {
        "preflight_sha256": sha256_file(audit_path),
        "target_sample_manifest_sha256": sha256_file(manifest_path),
        "target_sample_config_sha256": sha256_file(sample_config_path),
        "target_sample_records_sha256": sha256_file(sample_records_path),
        "target_sample_order_sha256": _sample_order_hash(records),
        "target_feature_receipt_sha256": sha256_file(feature_dir / "result.json"),
        "target_feature_cache_sha256": feature_receipt["feature_cache_sha256"],
        "target_sample_count": len(records),
        "target_sample_summary_by_task": sample_summaries,
        "normalization_receipt": stats_receipt,
    }
    return data, tensor_stats, records, provenance, stats


def _task_prediction_metrics(
    records: list[dict],
    prediction: dict[str, np.ndarray],
    task: str,
    stats: dict[str, np.ndarray],
) -> dict:
    indices = np.asarray([index for index, row in enumerate(records) if row["task"] == task])
    if not len(indices):
        raise ValueError(f"target task has no rows: {task}")
    action = regression_metrics(
        prediction["action_target"][indices],
        prediction["action_prediction"][indices],
        stats["action_mean"],
        stats["action_std"],
    )
    result = {"sample_count": int(len(indices)), "action": action}
    if "future_state_target" in prediction:
        result["future_state"] = regression_metrics(
            prediction["future_state_target"][indices],
            prediction["future_state_prediction"][indices],
            stats["future_mean"],
            stats["future_std"],
        )
    return result


def evaluate_target_task_transfer_once(
    samples_dir: Path,
    feature_dir: Path,
    preflight_dir: Path,
    pretraining_samples: Path,
    source_run: Path,
    output_dir: Path,
    *,
    device_name: str = "cuda",
    batch_size: int = 64,
) -> dict:
    import torch

    from scripts.pretrained_reuse.evaluate_robocasa_target_human import (
        EXPECTED_CHECKPOINTS,
        EXPECTED_MODEL_SOURCE_SHA256,
        EXPECTED_SOURCE_COMMIT,
        EXPECTED_SOURCE_SAMPLE_CONFIG,
        EXPECTED_SOURCE_SAMPLE_RECORDS,
        EXPECTED_SOURCE_SPLIT,
        EXPECTED_TRAIN_RUNNER_SHA256,
        _score_arm,
        sha256_file,
    )
    from scripts.pretrained_reuse.robocasa_target_metrics import (
        aggregate_scene_and_episode_metrics,
        paired_scene_bootstrap,
    )

    if output_dir.exists():
        raise FileExistsError(output_dir)
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    run_config_path = source_run / "config.json"
    run_config = json.loads(run_config_path.read_text(encoding="utf-8"))
    if run_config.get("source_commit") != EXPECTED_SOURCE_COMMIT:
        raise ValueError("source run commit differs from frozen model provenance")
    if run_config.get("runner_sha256") != EXPECTED_TRAIN_RUNNER_SHA256:
        raise ValueError("source training runner differs from frozen model provenance")
    if run_config.get("model_source_sha256") != EXPECTED_MODEL_SOURCE_SHA256:
        raise ValueError("source model implementation differs from frozen model provenance")
    if sha256_file(Path(__file__).with_name("fit_robocasa_multitask.py")) != (
        EXPECTED_TRAIN_RUNNER_SHA256
    ):
        raise ValueError("source training runner has changed")
    if sha256_file(Path(__file__).with_name("robocasa_multitask_model.py")) != (
        EXPECTED_MODEL_SOURCE_SHA256
    ):
        raise ValueError("source model implementation has changed")
    if run_config.get("seed") != 17 or run_config.get("split_hash") != EXPECTED_SOURCE_SPLIT:
        raise ValueError("source run seed or scene split differs from frozen values")
    if sha256_file(pretraining_samples / "config.json") != EXPECTED_SOURCE_SAMPLE_CONFIG:
        raise ValueError("source sample config differs from frozen train-only normalization")
    if sha256_file(pretraining_samples / "records.jsonl") != EXPECTED_SOURCE_SAMPLE_RECORDS:
        raise ValueError("source sample records differ from frozen train-only normalization")

    device = torch.device(device_name)
    torch.set_num_threads(2)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started_utc = datetime.now(UTC)
    started = time.perf_counter()
    data, tensor_stats, records, provenance, raw_stats = _prepare_transfer_data(
        samples_dir, feature_dir, preflight_dir, pretraining_samples, device
    )
    task_names = sorted({row["task"] for row in records})
    predictions_by_arm: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    checkpoint_receipts: dict[str, dict] = {}
    per_task: dict[str, dict[str, dict]] = {}
    per_scene: dict[str, dict[str, list[dict]]] = {}
    per_episode: dict[str, dict[str, list[dict]]] = {}
    bootstrap: dict[str, dict[str, dict]] = {}

    for name in ("cross_attention_multitask", "cross_attention_action_only"):
        receipt_path = source_run / name / "result.json"
        checkpoint_path = source_run / name / "best.pt"
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        _, model_predictions, checkpoint_info = _score_arm(
            name=name,
            checkpoint_path=checkpoint_path,
            checkpoint_receipt=receipt,
            data=data,
            stats=tensor_stats,
            records=records,
            device=device,
            batch_size=batch_size,
        )
        if checkpoint_info["checkpoint_sha256"] != EXPECTED_CHECKPOINTS[name]:
            raise ValueError(f"unexpected selected checkpoint for {name}")
        checkpoint_receipts[name] = {
            **checkpoint_info,
            "source_result_sha256": sha256_file(receipt_path),
            "source_best_epoch": receipt.get("best_epoch"),
        }
        predictions_by_arm[name] = model_predictions
        per_task[name] = {}
        per_scene[name] = {}
        per_episode[name] = {}
        bootstrap[name] = {}
        controls = ["none"] if name == "cross_attention_action_only" else [
            "none",
            "zero_video",
            "zero_state",
            "zero_text",
        ]
        for control in controls:
            prediction = model_predictions[control]
            per_task[name][control] = {}
            per_scene[name][control] = []
            per_episode[name][control] = []
            for task in task_names:
                per_task[name][control][task] = _task_prediction_metrics(
                    records, prediction, task, raw_stats
                )
                indices = [index for index, row in enumerate(records) if row["task"] == task]
                task_records = [records[index] for index in indices]
                task_prediction = {
                    key: values[indices]
                    for key, values in prediction.items()
                    if key in {
                        "action_target",
                        "action_prediction",
                        "future_state_target",
                        "future_state_prediction",
                    }
                }
                task_scene, task_episode = aggregate_scene_and_episode_metrics(
                    task_records, task_prediction, raw_stats
                )
                per_scene[name][control].extend(
                    {"task": task, **row} for row in task_scene
                )
                per_episode[name][control].extend(
                    {"task": task, **row} for row in task_episode
                )
        if name == "cross_attention_multitask":
            for task in task_names:
                task_scene_by_control = {
                    control: {
                        row["scene_group"]: row["action"]["mae"]
                        for row in per_scene[name][control]
                        if row["task"] == task
                    }
                    for control in controls
                }
                bootstrap[name][task] = {
                    control: paired_scene_bootstrap(
                        task_scene_by_control["none"], task_scene_by_control[control]
                    )
                    for control in controls
                    if control != "none"
                }

    train_mean_prediction = np.broadcast_to(
        raw_stats["action_mean"], (len(records), len(raw_stats["action_mean"]))
    ).copy()
    action_target_array = data["action_targets"].detach().cpu().numpy()
    baseline_prediction = {
        "action_target": action_target_array,
        "action_prediction": train_mean_prediction,
    }
    baseline_by_task = {
        task: _task_prediction_metrics(records, baseline_prediction, task, raw_stats)
        for task in task_names
    }

    output_dir.mkdir(parents=True)
    prediction_path = output_dir / "target-predictions.jsonl"
    multitask_predictions = predictions_by_arm["cross_attention_multitask"]
    action_only_predictions = predictions_by_arm["cross_attention_action_only"]
    with prediction_path.open("w", encoding="utf-8") as stream:
        for index, row in enumerate(records):
            item = {
                "sample_id": row["sample_id"],
                "task": row["task"],
                "scene_group": row["scene_group"],
                "episode_index": int(row["episode_index"]),
                "query_frame_index": int(row["query_frame_index"]),
                "action_target": action_target_array[index].tolist(),
                "source_train_global_mean_action_prediction": train_mean_prediction[index].tolist(),
                "cross_attention_multitask": {
                    control: multitask_predictions[control]["action_prediction"][index].tolist()
                    for control in ["none", "zero_video", "zero_state", "zero_text"]
                },
                "cross_attention_action_only": {
                    "full": action_only_predictions["none"]["action_prediction"][index].tolist()
                },
            }
            if "future_state_target" in multitask_predictions["none"]:
                item["future_state_target"] = multitask_predictions["none"][
                    "future_state_target"
                ][index].tolist()
                item["future_state_prediction"] = multitask_predictions["none"][
                    "future_state_prediction"
                ][index].tolist()
            stream.write(json.dumps(item, sort_keys=True) + "\n")

    result = {
        "schema_version": 1,
        "status": "completed_fixed_target_task_transfer_evaluation",
        "protocol_id": "robocasa-target-task-transfer-oneshot-20261130",
        "evaluation_type": "task-separated human action imitation; not option-choice quality",
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_run_config_sha256": sha256_file(run_config_path),
        "source_run_config": run_config,
        **provenance,
        "checkpoint_receipts": checkpoint_receipts,
        "metrics_by_task": per_task,
        "metrics_by_scene_and_episode": {"scene": per_scene, "episode": per_episode},
        "paired_scene_bootstrap_control_minus_full": bootstrap,
        "source_train_global_mean_baseline_by_task": baseline_by_task,
        "target_data_used_for_fit_normalization_or_selection": False,
        "decision_probability_metrics": None,
        "metrics_pooled_across_tasks": False,
        "target_predictions_sha256": sha256_file(prediction_path),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "peak_vram_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
        "elapsed_seconds": time.perf_counter() - started,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "started_utc": started_utc.isoformat(),
        "finished_utc": datetime.now(UTC).isoformat(),
    }
    result_path = output_dir / "result.json"
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--pretraining-samples", type=Path, required=True)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    result = evaluate_target_task_transfer_once(
        args.samples,
        args.features,
        args.preflight,
        args.pretraining_samples,
        args.source_run,
        args.output,
        device_name=args.device,
        batch_size=args.batch_size,
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
