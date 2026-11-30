"""One-shot state-feedback rollout for the fixed RoboCasa multi-branch model.

The diagnostic feeds predicted future proprioception into later state histories
while retaining the actually observed video features and instruction. It is not
an autonomous video/action world-model rollout and performs no fitting.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def denormalize_predictions(values: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Return predictions in source units using train-only statistics."""
    if values.shape[-1:] != mean.shape or mean.shape != std.shape:
        raise ValueError("prediction and normalization dimensions differ")
    if not np.isfinite(values).all() or not np.isfinite(mean).all():
        raise ValueError("prediction and normalization mean must be finite")
    if not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError("normalization std must be finite and positive")
    return values * std + mean


def replace_predicted_history(
    state_history: np.ndarray,
    history_frame_indices: list[int],
    predicted_states_by_frame: dict[int, np.ndarray],
) -> tuple[np.ndarray, int]:
    """Replace only prior observations whose timestamps have predictions."""
    if state_history.shape != (4, 16) or len(history_frame_indices) != 4:
        raise ValueError("expected four 16-value state observations and frame indices")
    result = state_history.copy()
    replacements = 0
    for index, frame in enumerate(history_frame_indices):
        predicted = predicted_states_by_frame.get(frame)
        if predicted is not None:
            if predicted.shape != (16,) or not np.isfinite(predicted).all():
                raise ValueError("predicted feedback state must be finite and 16-dimensional")
            result[index] = predicted
            replacements += 1
    return result, replacements


def _metrics(
    records: list[dict[str, Any]],
    action_target: np.ndarray,
    action_prediction: np.ndarray,
    future_target: np.ndarray,
    future_prediction: np.ndarray,
    stage_labels: np.ndarray,
    stage_probabilities: np.ndarray,
    rollout_steps: np.ndarray,
) -> dict[str, Any]:
    task_names = sorted({str(record["task"]) for record in records})
    action_row_mae = np.abs(action_target - action_prediction).mean(axis=1)
    future_row_mae = np.abs(future_target - future_prediction).mean(axis=1)
    per_task: dict[str, Any] = {}
    for task in task_names:
        indices = np.asarray([record["task"] == task for record in records])
        per_task[task] = {
            "count": int(indices.sum()),
            "action_mae": float(action_row_mae[indices].mean()),
            "future_state_mae": float(future_row_mae[indices].mean()),
        }

    stage_indices = stage_labels >= 0
    if stage_indices.any():
        probs = stage_probabilities[stage_indices]
        labels = stage_labels[stage_indices]
        one_hot = np.eye(probs.shape[1], dtype=np.float64)[labels]
        confidence = probs.max(axis=1)
        correct = probs.argmax(axis=1) == labels
        ece = 0.0
        for bin_index in range(15):
            low, high = bin_index / 15, (bin_index + 1) / 15
            in_bin = (confidence >= low) & (
                confidence <= high if bin_index == 14 else confidence < high
            )
            if in_bin.any():
                ece += float(
                    in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
                )
        stage_result: dict[str, Any] | None = {
            "count": int(stage_indices.sum()),
            "accuracy": float(correct.mean()),
            "nll": float(-np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1)).mean()),
            "brier": float(np.square(probs - one_hot).sum(axis=1).mean()),
            "ece_15": ece,
        }
    else:
        stage_result = None

    buckets: dict[str, Any] = {}
    for name, mask in (
        ("step_0", rollout_steps == 0),
        ("steps_1_to_4", (rollout_steps >= 1) & (rollout_steps <= 4)),
        ("steps_5_plus", rollout_steps >= 5),
    ):
        if mask.any():
            buckets[name] = {
                "count": int(mask.sum()),
                "action_mae": float(action_row_mae[mask].mean()),
                "future_state_mae": float(future_row_mae[mask].mean()),
            }
    return {
        "count": len(records),
        "macro_task_action_mae": float(np.mean([v["action_mae"] for v in per_task.values()])),
        "macro_task_future_state_mae": float(
            np.mean([v["future_state_mae"] for v in per_task.values()])
        ),
        "per_task": per_task,
        "stage": stage_result,
        "rollout_depth_seconds": buckets,
    }


def _scene_bootstrap_delta(
    records: list[dict[str, Any]],
    action_target: np.ndarray,
    teacher_action: np.ndarray,
    feedback_action: np.ndarray,
    future_target: np.ndarray,
    teacher_future: np.ndarray,
    feedback_future: np.ndarray,
    *,
    seed: int = 17,
    replicates: int = 10_000,
) -> dict[str, Any]:
    """Paired descriptive bootstrap over validation scene groups."""
    scenes = sorted({str(record["scene_group"]) for record in records})
    tasks = sorted({str(record["task"]) for record in records})
    sums: dict[tuple[str, str], list[float | int]] = {
        (scene, task): [0.0, 0.0, 0] for scene in scenes for task in tasks
    }
    for i, record in enumerate(records):
        key = (str(record["scene_group"]), str(record["task"]))
        sums[key][0] = float(sums[key][0]) + float(
            np.abs(action_target[i] - feedback_action[i]).mean()
            - np.abs(action_target[i] - teacher_action[i]).mean()
        )
        sums[key][1] = float(sums[key][1]) + float(
            np.abs(future_target[i] - feedback_future[i]).mean()
            - np.abs(future_target[i] - teacher_future[i]).mean()
        )
        sums[key][2] = int(sums[key][2]) + 1

    action_delta = np.zeros((len(scenes), len(tasks)), dtype=np.float64)
    future_delta = np.zeros_like(action_delta)
    counts = np.zeros_like(action_delta)
    for scene_index, scene in enumerate(scenes):
        for task_index, task in enumerate(tasks):
            values = sums[(scene, task)]
            action_delta[scene_index, task_index] = float(values[0])
            future_delta[scene_index, task_index] = float(values[1])
            counts[scene_index, task_index] = int(values[2])

    rng = np.random.default_rng(seed)
    boot_action: list[float] = []
    boot_future: list[float] = []
    for sample in rng.integers(0, len(scenes), size=(replicates, len(scenes))):
        selected_counts = counts[sample].sum(axis=0)
        present_tasks = selected_counts > 0
        action_by_task = (
            action_delta[sample].sum(axis=0)[present_tasks] / selected_counts[present_tasks]
        )
        future_by_task = (
            future_delta[sample].sum(axis=0)[present_tasks] / selected_counts[present_tasks]
        )
        boot_action.append(float(action_by_task.mean()))
        boot_future.append(float(future_by_task.mean()))
    return {
        "method": "paired percentile bootstrap resampling scene_group with replacement",
        "scene_groups": len(scenes),
        "replicates": replicates,
        "seed": seed,
        "difference_direction": "state_feedback_minus_teacher_forced; lower error is better",
        "macro_task_action_mae_delta_95_ci": [
            float(np.quantile(boot_action, 0.025)),
            float(np.quantile(boot_action, 0.975)),
        ],
        "macro_task_future_state_mae_delta_95_ci": [
            float(np.quantile(boot_future, 0.025)),
            float(np.quantile(boot_future, 0.975)),
        ],
        "validation_is_checkpoint_selection_data": True,
    }


def evaluate(
    *, samples_dir: Path, features_dir: Path, checkpoint: Path, output_dir: Path
) -> dict[str, Any]:
    import torch

    from scripts.pretrained_reuse.robocasa_multitask_model import RoboCasaMultiTaskReadout

    if output_dir.exists():
        raise FileExistsError(output_dir)
    fit_root = checkpoint.parent.parent
    fit_config = json.loads((fit_root / "config.json").read_text(encoding="utf-8"))
    fit_summary = json.loads((checkpoint.parent / "result.json").read_text(encoding="utf-8"))
    checkpoint_sha = sha256_file(checkpoint)
    if checkpoint_sha != fit_summary["best_checkpoint_sha256"]:
        raise ValueError("checkpoint hash does not match the saved best-checkpoint result")
    if fit_config["sample_config_sha256"] != sha256_file(samples_dir / "config.json"):
        raise ValueError("sample configuration hash differs from the fitted run")
    if fit_config["sample_records_sha256"] != sha256_file(samples_dir / "records.jsonl"):
        raise ValueError("sample record hash differs from the fitted run")
    feature_result = json.loads((features_dir / "result.json").read_text(encoding="utf-8"))
    if fit_config["feature_cache_sha256"] != feature_result["feature_cache_sha256"]:
        raise ValueError("feature cache hash differs from the fitted run")

    records = [
        json.loads(line)
        for line in (samples_dir / "records.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    with np.load(samples_dir / "targets-and-inputs.npz", allow_pickle=False) as source:
        source_arrays = {key: source[key] for key in source.files}
    with np.load(features_dir / "frozen-features.npz", allow_pickle=False) as cache:
        features = {key: cache[key] for key in cache.files}
    if len(records) != len(source_arrays["state_sequences"]):
        raise ValueError("sample record and numeric array counts differ")
    if len(records) != len(features["sample_text_feature_ids"]):
        raise ValueError("sample record and cached feature counts differ")

    train_indices = np.asarray([i for i, row in enumerate(records) if row["split"] == "train"])
    validation_indices = np.asarray(
        [i for i, row in enumerate(records) if row["split"] == "validation"]
    )
    if len(validation_indices) != fit_config["counts"]["validation_samples"]:
        raise ValueError("validation sample count differs from the fitted run")
    if {records[i]["scene_group"] for i in train_indices} & {
        records[i]["scene_group"] for i in validation_indices
    }:
        raise ValueError("train and validation scene groups overlap")

    raw_states = source_arrays["state_sequences"].astype(np.float32)
    actions = source_arrays["action_targets"].astype(np.float32)
    future_targets = source_arrays["future_state_targets"].astype(np.float32)
    state_mean = raw_states[train_indices].mean(axis=(0, 1))
    state_std = np.maximum(raw_states[train_indices].std(axis=(0, 1)), 1e-6)
    action_mean = actions[train_indices].mean(axis=0)
    action_std = np.maximum(actions[train_indices].std(axis=0), 1e-6)
    future_mean = future_targets[train_indices].mean(axis=0)
    future_std = np.maximum(future_targets[train_indices].std(axis=0), 1e-6)

    raw_stage_ids = [-1 if row.get("stage_id") is None else int(row["stage_id"]) for row in records]
    raw_stage_vocabulary = sorted(int(key) for key in fit_config["stage_vocabulary_train_only"])
    raw_to_class = {raw: index for index, raw in enumerate(raw_stage_vocabulary)}
    stage_labels = np.full(len(records), -1, dtype=np.int64)
    for index in validation_indices:
        raw_id = raw_stage_ids[index]
        if raw_id >= 0:
            if raw_id not in raw_to_class:
                raise ValueError("validation stage label absent from train-only vocabulary")
            stage_labels[index] = raw_to_class[raw_id]

    torch.set_num_threads(2)
    model = RoboCasaMultiTaskReadout(
        stage_classes=len(raw_stage_vocabulary), fusion="cross_attention"
    ).cpu()
    state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    video_features = features["unique_video_features"].astype(np.float32)
    video_ids = features["sample_video_feature_ids"].astype(np.int64)
    text_features = features["text_features"].astype(np.float32)
    text_ids = features["sample_text_feature_ids"].astype(np.int64)
    if video_ids.shape != (len(records), 4):
        raise ValueError("unexpected cached video feature ID shape")
    if np.any(video_ids < 0) or np.any(video_ids >= len(video_features)):
        raise ValueError("cached video feature ID is out of bounds")
    if np.any(text_ids < 0) or np.any(text_ids >= len(text_features)):
        raise ValueError("cached text feature ID is out of bounds")

    validation_records = [records[index] for index in validation_indices]
    validation_actions = actions[validation_indices]
    validation_future = future_targets[validation_indices]
    validation_labels = stage_labels[validation_indices]
    validation_steps = np.asarray(
        [(int(row["query_frame_index"]) - 60) // 20 for row in validation_records],
        dtype=np.int64,
    )
    validation_scenes = {row["scene_group"] for row in validation_records}
    if len(validation_scenes) != fit_config["counts"]["validation_scene_groups"]:
        raise ValueError("validation scene-group count differs from fitted run")

    def forward_rows(indices: np.ndarray, state_values: np.ndarray) -> dict[str, np.ndarray]:
        tensors = {
            "video": torch.from_numpy(video_features[video_ids[indices]]),
            "state": torch.from_numpy((state_values - state_mean) / state_std),
            "text": torch.from_numpy(text_features[text_ids[indices]]),
        }
        with torch.inference_mode():
            output = model(tensors["video"], tensors["state"], tensors["text"])
        return {key: value.numpy() for key, value in output.items()}

    teacher_forced_outputs: dict[str, np.ndarray] = {}
    with torch.inference_mode():
        for start in range(0, len(validation_indices), 128):
            batch_indices = validation_indices[start : start + 128]
            batch_outputs = forward_rows(batch_indices, raw_states[batch_indices])
            for key, value in batch_outputs.items():
                teacher_forced_outputs.setdefault(key, []).append(value)
    teacher_forced_outputs = {
        key: np.concatenate(values, axis=0) for key, values in teacher_forced_outputs.items()
    }
    teacher_action = denormalize_predictions(
        teacher_forced_outputs["action"], action_mean, action_std
    )
    teacher_future = denormalize_predictions(
        teacher_forced_outputs["future_state"], future_mean, future_std
    )
    teacher_stage_probabilities = torch.softmax(
        torch.from_numpy(teacher_forced_outputs["stage_logits"]), dim=1
    ).numpy()

    saved_prediction_path = checkpoint.parent / "validation-predictions.jsonl"
    if sha256_file(saved_prediction_path) != fit_summary["validation_predictions_sha256"]:
        raise ValueError("saved fitted validation predictions fail their recorded hash")
    saved_predictions = [
        json.loads(line)
        for line in saved_prediction_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    expected_sample_ids = [row["sample_id"] for row in validation_records]
    if [row["sample_id"] for row in saved_predictions] != expected_sample_ids:
        raise ValueError("saved validation prediction order differs from frozen sample IDs")
    parity_max_delta = 0.0
    for key, expected_key, actual in (
        ("action", "action_prediction_raw", teacher_action),
        (
            "future_state",
            "future_state_prediction_normalized",
            teacher_forced_outputs["future_state"],
        ),
        ("stage_probabilities", "stage_logits", teacher_stage_probabilities),
    ):
        expected = np.asarray([row[expected_key] for row in saved_predictions], dtype=np.float32)
        if key == "stage_probabilities":
            expected = np.exp(expected - expected.max(axis=1, keepdims=True))
            expected /= expected.sum(axis=1, keepdims=True)
        if expected.shape != actual.shape:
            raise ValueError(f"teacher-forced {key} output shape differs from saved reference")
        delta = float(np.max(np.abs(expected - actual)))
        parity_max_delta = max(parity_max_delta, delta)
        if not np.allclose(expected, actual, rtol=1e-3, atol=2e-3):
            raise ValueError(
                "teacher-forced output differs from saved reference: "
                f"key={key}, max_abs_delta={delta}"
            )

    ordered = sorted(
        range(len(validation_indices)),
        key=lambda position: (
            validation_records[position]["task"],
            validation_records[position]["episode_index"],
            validation_records[position]["query_frame_index"],
        ),
    )
    feedback_actions = np.empty_like(teacher_action)
    feedback_future = np.empty_like(teacher_future)
    feedback_stage_probs = np.empty_like(teacher_stage_probabilities)
    predicted_state_by_episode: dict[tuple[str, int], dict[int, np.ndarray]] = defaultdict(dict)
    feedback_states_used = np.zeros(len(validation_records), dtype=np.int64)
    replacement_counts = np.zeros(len(validation_records), dtype=np.int64)
    for position in ordered:
        original_index = int(validation_indices[position])
        record = validation_records[position]
        episode_key = (str(record["task"]), int(record["episode_index"]))
        episode_predictions = predicted_state_by_episode[episode_key]
        state_history, replacement_counts[position] = replace_predicted_history(
            raw_states[original_index],
            [int(value) for value in record["history_frame_indices"]],
            episode_predictions,
        )
        feedback_states_used[position] = replacement_counts[position]
        outputs = forward_rows(np.asarray([original_index]), state_history[None, ...])
        feedback_actions[position] = denormalize_predictions(
            outputs["action"][0], action_mean, action_std
        )
        predicted_raw_state = denormalize_predictions(
            outputs["future_state"][0], future_mean, future_std
        )
        future_frame = int(record["future_frame_index"])
        if future_frame in episode_predictions:
            raise ValueError("duplicate state-feedback target timestamp within an episode")
        episode_predictions[future_frame] = predicted_raw_state.astype(np.float32)
        feedback_future[position] = predicted_raw_state
        feedback_stage_probs[position] = torch.softmax(
            torch.from_numpy(outputs["stage_logits"]), dim=1
        ).numpy()[0]

    teacher_metrics = _metrics(
        validation_records,
        validation_actions,
        teacher_action,
        validation_future,
        teacher_future,
        validation_labels,
        teacher_stage_probabilities,
        validation_steps,
    )
    feedback_metrics = _metrics(
        validation_records,
        validation_actions,
        feedback_actions,
        validation_future,
        feedback_future,
        validation_labels,
        feedback_stage_probs,
        validation_steps,
    )
    bootstrap = _scene_bootstrap_delta(
        validation_records,
        validation_actions,
        teacher_action,
        feedback_actions,
        validation_future,
        teacher_future,
        feedback_future,
    )

    output_dir.mkdir(parents=True)
    prediction_path = output_dir / "state-feedback-predictions.npz"
    np.savez_compressed(
        prediction_path,
        validation_indices=validation_indices,
        sample_ids=np.asarray([row["sample_id"] for row in validation_records]),
        teacher_action=teacher_action,
        feedback_action=feedback_actions,
        action_target=validation_actions,
        teacher_future_state=teacher_future,
        feedback_future_state=feedback_future,
        future_state_target=validation_future,
        teacher_stage_probabilities=teacher_stage_probabilities,
        feedback_stage_probabilities=feedback_stage_probs,
        stage_labels=validation_labels,
        rollout_steps=validation_steps,
        feedback_states_used=feedback_states_used,
        feedback_history_replacements=replacement_counts,
    )
    result = {
        "schema_version": 1,
        "status": "ONE_SHOT_POSTHOC_STATE_FEEDBACK_DIAGNOSTIC",
        "started_from_existing_checkpoint": True,
        "training_performed": False,
        "checkpoint_selection_performed": False,
        "validation_is_checkpoint_selection_data": True,
        "checkpoint_sha256": checkpoint_sha,
        "sample_config_sha256": sha256_file(samples_dir / "config.json"),
        "fit_source_commit": fit_config["source_commit"],
        "fit_config_sha256": sha256_file(fit_root / "config.json"),
        "sample_records_sha256": sha256_file(samples_dir / "records.jsonl"),
        "feature_cache_sha256": fit_config["feature_cache_sha256"],
        "predictions_sha256": sha256_file(prediction_path),
        "teacher_forced_reference_predictions_sha256": sha256_file(saved_prediction_path),
        "teacher_forced_reference_parity_max_abs_delta": parity_max_delta,
        "teacher_forced_reference_parity_tolerance": {
            "rtol": 1e-3,
            "atol": 2e-3,
            "reason": (
                "CPU versus saved CUDA inference numerical tolerance, "
                "fixed before feedback comparison"
            ),
        },
        "prediction_path": str(prediction_path),
        "input_integrity": {
            "validation_rows": len(validation_records),
            "validation_episodes": len(
                {(row["task"], row["episode_index"]) for row in validation_records}
            ),
            "validation_scene_groups": len(validation_scenes),
            "train_validation_scene_overlap": False,
            "feedback_rows_with_replaced_state_history": int((replacement_counts > 0).sum()),
            "feedback_history_replacements_total": int(replacement_counts.sum()),
        },
        "conditions": {
            "teacher_forced": "all four state inputs are observed; observed video/instruction",
            "state_feedback": (
                "predicted future state is reinserted at matching later frame indices; "
                "observed video/instruction remain available"
            ),
            "not_tested": [
                "predicted video or audio fed back",
                "action output fed to an environment or back into model input",
                "speech or drawing branches",
                "autonomous closed-loop control",
            ],
        },
        "teacher_forced": teacher_metrics,
        "state_feedback": feedback_metrics,
        "paired_scene_bootstrap": bootstrap,
        "resources": {
            "device": "cpu",
            "gpu_used": False,
            "cloud_compute": False,
            "model_parameters": sum(parameter.numel() for parameter in model.parameters()),
            "checkpoint_bytes": checkpoint.stat().st_size,
        },
    }
    (output_dir / "result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(
        samples_dir=args.samples.resolve(strict=True),
        features_dir=args.features.resolve(strict=True),
        checkpoint=args.checkpoint.resolve(strict=True),
        output_dir=args.output.resolve(),
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "teacher_forced": result["teacher_forced"],
                "state_feedback": result["state_feedback"],
                "paired_scene_bootstrap": result["paired_scene_bootstrap"],
                "resources": result["resources"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
