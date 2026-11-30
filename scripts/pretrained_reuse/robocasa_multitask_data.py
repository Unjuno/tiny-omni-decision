"""NumPy-only data checks for the RoboCasa multi-task experiment."""

from __future__ import annotations

import numpy as np


def align_future_video_targets(
    records: list[dict],
    sample_video_feature_ids: np.ndarray,
    unique_video_features: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Align next-query visual targets without crossing task, episode, scene or split."""
    ids = np.asarray(sample_video_feature_ids, dtype=np.int64)
    features = np.asarray(unique_video_features, dtype=np.float32)
    if ids.shape != (len(records), 4):
        raise ValueError("sample_video_feature_ids must have shape [samples,4]")
    if features.ndim != 2 or features.shape[1] != 768 or not np.isfinite(features).all():
        raise ValueError("unique video features must be a finite [frames,768] matrix")
    if ids.min(initial=0) < 0 or ids.max(initial=-1) >= len(features):
        raise ValueError("sample video feature index is outside the feature table")
    row_index = {}
    for index, row in enumerate(records):
        key = (str(row["task"]), int(row["episode_index"]), int(row["query_frame_index"]))
        if key in row_index:
            raise ValueError("duplicate task/episode/query sample")
        row_index[key] = index

    targets = np.zeros((len(records), 768), dtype=np.float32)
    valid = np.zeros(len(records), dtype=bool)
    for index, row in enumerate(records):
        key = (str(row["task"]), int(row["episode_index"]), int(row["future_frame_index"]))
        target_index = row_index.get(key)
        if target_index is None:
            continue
        target_record = records[target_index]
        if (
            target_record["split"] != row["split"]
            or target_record["scene_group"] != row["scene_group"]
            or int(target_record["history_frame_indices"][-1]) != int(row["future_frame_index"])
        ):
            raise ValueError("future video target crosses split, scene or time identity")
        targets[index] = features[int(ids[target_index, -1])]
        valid[index] = True
    if not np.isfinite(targets).all():
        raise ValueError("aligned future-video targets contain non-finite values")
    return targets, valid


def smoke_indices(
    records: list[dict],
    stage_labels: np.ndarray,
    split: str,
    *,
    limit: int,
    seed: int,
) -> np.ndarray:
    """Select a tiny deterministic smoke subset covering each task and stage."""
    if split not in {"train", "validation"}:
        raise ValueError("smoke split must be train or validation")
    if len(records) != len(stage_labels) or limit < 1:
        raise ValueError("invalid smoke records, labels, or limit")
    eligible = [index for index, row in enumerate(records) if row["split"] == split]
    if len(eligible) <= limit:
        return np.asarray(eligible, dtype=np.int64)

    mandatory: set[int] = set()
    tasks = sorted({records[index]["task"] for index in eligible})
    for task in tasks:
        task_indices = [index for index in eligible if records[index]["task"] == task]
        task_stages = sorted(
            {int(stage_labels[index]) for index in task_indices if stage_labels[index] >= 0}
        )
        if task_stages:
            for stage in task_stages:
                mandatory.add(
                    next(index for index in task_indices if int(stage_labels[index]) == stage)
                )
        else:
            mandatory.add(task_indices[0])
    if len(mandatory) > limit:
        raise ValueError("smoke limit is too small to cover all tasks and stage classes")

    remaining = np.asarray([index for index in eligible if index not in mandatory], dtype=np.int64)
    generator = np.random.default_rng(seed)
    generator.shuffle(remaining)
    selected = sorted(mandatory | set(remaining[: limit - len(mandatory)].tolist()))
    return np.asarray(selected, dtype=np.int64)


def per_task_future_video_mse(
    prediction_error: np.ndarray, valid_mask: np.ndarray, task_names: list[str]
) -> dict[str, dict[str, float | int | None]]:
    """Summarize normalized feature error without leaking masks across tasks."""
    errors = np.asarray(prediction_error, dtype=np.float64)
    valid = np.asarray(valid_mask, dtype=bool)
    if errors.ndim != 2 or valid.shape != (len(errors),) or len(task_names) != len(errors):
        raise ValueError("future-video metric arrays have incompatible shapes")
    result = {}
    task_array = np.asarray(task_names)
    for task in sorted(set(task_names)):
        selected = (task_array == task) & valid
        result[task] = {
            "count": int(selected.sum()),
            "mse": float(np.square(errors[selected]).mean()) if selected.any() else None,
        }
    return result
