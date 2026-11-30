"""Audit train-only future-state and future-video targets for OpenDrawer."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

EXPECTED_SPLIT_HASH = "b6fbca040b3d60fb136f22ca606177be8e3a121f175160b0043e203092c9b8be"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize_dimensions(values: np.ndarray) -> list[dict[str, Any]]:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("target values must be a finite matrix")
    result = []
    for dimension in range(matrix.shape[1]):
        column = matrix[:, dimension]
        result.append(
            {
                "dimension": dimension,
                "mean": float(column.mean()),
                "std": float(column.std()),
                "min": float(column.min()),
                "max": float(column.max()),
                "unique_values": int(np.unique(column).size),
                "adjacent_change_fraction": (
                    float(np.mean(np.diff(column) != 0)) if len(column) > 1 else None
                ),
            }
        )
    return result


def audit_targets(samples_dir: Path, feature_dir: Path) -> dict[str, Any]:
    sample_config_path = samples_dir / "config.json"
    feature_result_path = feature_dir / "result.json"
    sample_config = json.loads(sample_config_path.read_text(encoding="utf-8"))
    feature_result = json.loads(feature_result_path.read_text(encoding="utf-8"))
    if sample_config.get("split_hash") != EXPECTED_SPLIT_HASH:
        raise ValueError("sample config does not match the audited scene split")
    if sha256_file(sample_config_path) != feature_result.get("source_samples_config_sha256"):
        raise ValueError("feature cache uses a different sample config")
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
    with np.load(feature_dir / "frozen-features.npz", allow_pickle=False) as cache:
        video_features = cache["unique_video_features"].astype(np.float32)
        video_ids = cache["sample_video_feature_ids"].astype(np.int64)
    with np.load(samples_dir / "targets-and-inputs.npz", allow_pickle=False) as targets:
        states = targets["state_sequences"].astype(np.float32)
        actions = targets["action_targets"].astype(np.float32)
        future_states = targets["future_state_targets"].astype(np.float32)
    if not (len(records) == len(states) == len(actions) == len(future_states) == len(video_ids)):
        raise ValueError("sample records, labels, and feature rows are not aligned")
    if video_ids.shape != (len(records), 4):
        raise ValueError("unexpected video feature ID shape")
    if not all(np.isfinite(values).all() for values in (states, actions, future_states)):
        raise ValueError("sample targets contain non-finite values")
    if video_ids.min(initial=0) < 0 or video_ids.max(initial=-1) >= len(video_features):
        raise ValueError("video feature ID is outside the feature table")

    row_by_episode_query = {}
    for index, row in enumerate(records):
        key = (int(row["episode_index"]), int(row["query_frame_index"]))
        if key in row_by_episode_query:
            raise ValueError("duplicate episode/query row")
        row_by_episode_query[key] = index
    train_indices = [i for i, row in enumerate(records) if row["split"] == "train"]
    validation_indices = [i for i, row in enumerate(records) if row["split"] == "validation"]
    if not train_indices or not validation_indices:
        raise ValueError("both train and validation rows are required")
    if set(records[i]["scene_group"] for i in train_indices) & set(
        records[i]["scene_group"] for i in validation_indices
    ):
        raise ValueError("scene groups cross the train/validation split")

    aligned_future_video_ids = []
    aligned_current_video_ids = []
    unmatched_reasons = Counter()
    for i in train_indices:
        row = records[i]
        target_query = int(row["future_frame_index"])
        j = row_by_episode_query.get((int(row["episode_index"]), target_query))
        if j is None:
            unmatched_reasons["future frame is not another sampled query"] += 1
            continue
        next_row = records[j]
        if (
            next_row["split"] != "train"
            or next_row["scene_group"] != row["scene_group"]
            or next_row["history_frame_indices"][-1] != target_query
        ):
            raise ValueError("future video feature mapping crosses split or time identity")
        aligned_current_video_ids.append(int(video_ids[i, -1]))
        aligned_future_video_ids.append(int(video_ids[j, -1]))

    future_video = video_features[np.asarray(aligned_future_video_ids, dtype=np.int64)]
    current_video = video_features[np.asarray(aligned_current_video_ids, dtype=np.int64)]
    if len(future_video) == 0 or not np.isfinite(future_video).all():
        raise ValueError("no finite future video features are available")
    classes = np.where(
        actions[train_indices, 6] < -0.0500001,
        0,
        np.where(actions[train_indices, 6] > 0.0500001, 2, 1),
    )
    return {
        "schema_version": 1,
        "scope": "pretrain TRAIN split only; validation labels and target archive not summarized",
        "split_hash": sample_config["split_hash"],
        "sample_config_sha256": sha256_file(sample_config_path),
        "feature_cache_sha256": feature_result["feature_cache_sha256"],
        "feature_records_sha256": feature_result["records_sha256"],
        "train_samples": len(train_indices),
        "train_episodes": len({records[i]["episode_index"] for i in train_indices}),
        "train_scene_groups": len({records[i]["scene_group"] for i in train_indices}),
        "future_video_target_rows": len(aligned_future_video_ids),
        "future_video_target_coverage": len(aligned_future_video_ids) / len(train_indices),
        "future_video_unmatched_reasons": dict(unmatched_reasons),
        "action_class_counts_action6_deadband_005": {
            "negative_y": int(np.sum(classes == 0)),
            "neutral_y": int(np.sum(classes == 1)),
            "positive_y": int(np.sum(classes == 2)),
        },
        "action_dimensions": summarize_dimensions(actions[train_indices]),
        "future_state_dimensions": summarize_dimensions(future_states[train_indices]),
        "observed_state_dimensions": summarize_dimensions(states[train_indices, -1]),
        "future_state_exact_copy_fraction": float(
            np.mean(
                np.all(np.isclose(future_states[train_indices], states[train_indices, -1]), axis=1)
            )
        ),
        "future_video_feature_dimensions": summarize_dimensions(future_video),
        "mean_cosine_current_vs_future_video_feature": float(
            np.mean(
                np.sum(current_video[: len(future_video)] * future_video, axis=1)
                / np.maximum(
                    np.linalg.norm(current_video[: len(future_video)], axis=1)
                    * np.linalg.norm(future_video, axis=1),
                    1e-12,
                )
            )
        ),
        "validation_labels_read_for_selection": False,
        "sealed_audit_accessed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = audit_targets(args.samples, args.features)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                **{
                    k: result[k]
                    for k in (
                        "train_samples",
                        "future_video_target_rows",
                        "future_video_target_coverage",
                    )
                },
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
