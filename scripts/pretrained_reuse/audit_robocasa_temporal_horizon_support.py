"""Measure train-only target support at longer RoboCasa prediction horizons."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

EXPECTED_SPLIT_HASH = "49335e3cd50a7a4fb24e525099e702f9e9e91934ce66bf1933ce5698ea27302d"
EXPECTED_SAMPLE_CONFIG_SHA256 = "7439580ea9f2d8d5f5eb00775538fcb936138f6160bfb7bfb81c12175c5854af"
EXPECTED_SAMPLE_RECORDS_SHA256 = "ab2f026862794c229b83d2d9459e20be27a1fdfaa0cb801db13838b80d67330a"
EXPECTED_FEATURE_CACHE_SHA256 = "b6f1bbf6176bda0e8c0b9b7bc77f7eb4c3cc62cf27521d654f4c1259089445fd"
EXPECTED_FEATURE_RECORDS_SHA256 = EXPECTED_SAMPLE_RECORDS_SHA256
EXPECTED_TARGET_ARRAY_SHA256 = "8d9398d73c170869096b82cc56e3ac9b170fe8f58f76a4e6d23bcf9082334f9f"
HORIZONS_FRAMES = (20, 40, 80, 160)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def train_rows_and_indices(path: Path) -> tuple[list[dict[str, Any]], list[int]]:
    """Parse train records only; validation records are skipped after split routing."""
    rows = []
    indices = []
    sample_index = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            split_match = re.search(r'"split"\s*:\s*"([^"]+)"', line)
            if split_match is None or split_match.group(1) not in {"train", "validation"}:
                raise ValueError("sample record has missing or unknown split")
            if split_match.group(1) == "train":
                row = json.loads(line)
                if row.get("split") != "train":
                    raise ValueError("split prefilter disagrees with parsed train record")
                rows.append(row)
                indices.append(sample_index)
            sample_index += 1
    return rows, indices


def match_horizon_pairs(
    train_rows: list[dict[str, Any]], horizon_frames: int
) -> list[tuple[int, int]]:
    """Return same-task/episode/scene train row pairs at the exact requested horizon."""
    if horizon_frames not in HORIZONS_FRAMES:
        raise ValueError("horizon must be one of the predeclared 1/2/4/8-second offsets")
    row_by_query = {}
    for index, row in enumerate(train_rows):
        key = (str(row["task"]), int(row["episode_index"]), int(row["query_frame_index"]))
        if key in row_by_query:
            raise ValueError("duplicate task/episode/query identity in train records")
        row_by_query[key] = index

    pairs = []
    for source_index, row in enumerate(train_rows):
        key = (
            str(row["task"]),
            int(row["episode_index"]),
            int(row["query_frame_index"]) + horizon_frames,
        )
        target_index = row_by_query.get(key)
        if target_index is None:
            continue
        target = train_rows[target_index]
        if (
            row["split"] != "train"
            or target["split"] != "train"
            or row["scene_group"] != target["scene_group"]
            or row["task"] != target["task"]
            or row["episode_index"] != target["episode_index"]
            or int(target["history_frame_indices"][-1]) != key[-1]
        ):
            raise ValueError("temporal pair crosses a task, episode, scene, or split boundary")
        pairs.append((source_index, target_index))
    return pairs


def _cosine_similarity(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    numerator = np.sum(left * right, axis=1)
    denominator = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
    return numerator / np.maximum(denominator, 1e-12)


def _summarize_pairs(
    rows: list[dict[str, Any]],
    pairs: list[tuple[int, int]],
    state_sequences: np.ndarray,
    action_targets: np.ndarray,
    stage_ids: np.ndarray,
    video_features: np.ndarray,
) -> dict[str, Any]:
    if not pairs:
        return {"pair_count": 0}
    source = np.asarray([left for left, _ in pairs], dtype=np.int64)
    target = np.asarray([right for _, right in pairs], dtype=np.int64)
    source_state = state_sequences[source, -1].astype(np.float64)
    target_state = state_sequences[target, -1].astype(np.float64)
    source_action = action_targets[source].astype(np.float64)
    target_action = action_targets[target].astype(np.float64)
    source_stage = stage_ids[source]
    target_stage = stage_ids[target]
    stage_mask = (source_stage >= 0) & (target_stage >= 0)
    source_video = video_features[source]
    target_video = video_features[target]
    video_cosine = _cosine_similarity(source_video, target_video)
    paired_rows = [rows[index] for index in source]

    def summarize(selected: np.ndarray) -> dict[str, Any]:
        state_left = source_state[selected]
        state_right = target_state[selected]
        action_left = source_action[selected]
        action_right = target_action[selected]
        stage_keep = stage_mask[selected]
        video_left = source_video[selected]
        video_right = target_video[selected]
        cosine = video_cosine[selected]
        state_diff = state_right - state_left
        action_diff = action_right - action_left
        stage_left = source_stage[selected]
        stage_right = target_stage[selected]
        return {
            "pair_count": int(selected.sum()),
            "state": {
                "exact_persistence_fraction": float(
                    np.all(np.isclose(state_left, state_right, atol=1e-7, rtol=0), axis=1).mean()
                ),
                "mean_absolute_delta": float(np.abs(state_diff).mean()),
                "mean_l2_delta": float(np.linalg.norm(state_diff, axis=1).mean()),
            },
            "action": {
                "exact_persistence_fraction": float(
                    np.all(np.isclose(action_left, action_right, atol=1e-7, rtol=0), axis=1).mean()
                ),
                "mean_absolute_delta": float(np.abs(action_diff).mean()),
                "changed_channel_fraction": float((np.abs(action_diff) > 1e-7).mean()),
            },
            "simulator_stage": {
                "valid_pair_count": int(stage_keep.sum()),
                "transition_fraction": (
                    float(np.mean(stage_left[stage_keep] != stage_right[stage_keep]))
                    if stage_keep.any()
                    else None
                ),
            },
            "video_feature": {
                "mean_cosine_current_to_future": float(cosine.mean()),
                "mean_squared_error_persistence_baseline": float(
                    np.square(video_right.astype(np.float64) - video_left.astype(np.float64)).mean()
                ),
            },
        }

    result = {
        "pair_count": len(pairs),
        "unique_episodes": len(
            {(row["task"], int(row["episode_index"])) for row in paired_rows}
        ),
        "unique_scene_groups": len({row["scene_group"] for row in paired_rows}),
        "pooled_metrics": summarize(np.ones(len(pairs), dtype=bool)),
        "per_task": {},
    }
    task_names = np.asarray([row["task"] for row in paired_rows])
    for task in sorted(set(task_names.tolist())):
        selected = task_names == task
        task_rows = [row for row, keep in zip(paired_rows, selected, strict=True) if keep]
        result["per_task"][task] = {
            "unique_episodes": len({int(row["episode_index"]) for row in task_rows}),
            "unique_scene_groups": len({row["scene_group"] for row in task_rows}),
            **summarize(selected),
        }
    return result


def audit(samples_dir: Path, features_dir: Path) -> dict[str, Any]:
    config_path = samples_dir / "config.json"
    sample_records_path = samples_dir / "records.jsonl"
    feature_records_path = features_dir / "records.jsonl"
    feature_cache_path = features_dir / "frozen-features.npz"
    feature_result_path = features_dir / "result.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    feature_result = json.loads(feature_result_path.read_text(encoding="utf-8"))
    hashes = {
        "sample_config_sha256": sha256_file(config_path),
        "sample_records_sha256": sha256_file(sample_records_path),
        "feature_records_sha256": sha256_file(feature_records_path),
        "feature_cache_sha256": sha256_file(feature_cache_path),
    }
    expected = {
        "sample_config_sha256": EXPECTED_SAMPLE_CONFIG_SHA256,
        "sample_records_sha256": EXPECTED_SAMPLE_RECORDS_SHA256,
        "feature_records_sha256": EXPECTED_FEATURE_RECORDS_SHA256,
        "feature_cache_sha256": EXPECTED_FEATURE_CACHE_SHA256,
    }
    if config.get("split_hash") != EXPECTED_SPLIT_HASH:
        raise ValueError("unexpected frozen scene split")
    if hashes != expected:
        raise ValueError("source artifact hash differs from the frozen receipt")
    if feature_result.get("source_samples_config_sha256") != hashes["sample_config_sha256"]:
        raise ValueError("feature cache does not match frozen sample configuration")
    if feature_result.get("records_sha256") != hashes["feature_records_sha256"]:
        raise ValueError("feature cache record hash does not match its run metadata")
    if feature_result.get("feature_cache_sha256") != hashes["feature_cache_sha256"]:
        raise ValueError("feature cache hash does not match its run metadata")
    if feature_result.get("source_records_sha256") != hashes["sample_records_sha256"]:
        raise ValueError("feature cache source-record hash does not match frozen sample records")

    rows, sample_indices = train_rows_and_indices(feature_records_path)
    if len(rows) != config["train_samples"]:
        raise ValueError("train record count differs from frozen configuration")
    if sha256_file(sample_records_path) != hashes["sample_records_sha256"]:
        raise ValueError("sample record file changed during audit")

    with np.load(feature_cache_path, allow_pickle=False) as cache:
        video_features_all = cache["unique_video_features"].astype(np.float32)
        video_ids_all = cache["sample_video_feature_ids"].astype(np.int64)
    target_array_path = samples_dir / "targets-and-inputs.npz"
    target_array_sha256 = sha256_file(target_array_path)
    if target_array_sha256 != EXPECTED_TARGET_ARRAY_SHA256:
        raise ValueError("frozen train/validation target array hash mismatch")
    with np.load(target_array_path, allow_pickle=False) as targets:
        state_all = targets["state_sequences"].astype(np.float32)
        action_all = targets["action_targets"].astype(np.float32)
        stage_all = targets["stage_ids"].astype(np.int64)
    train_index_array = np.asarray(sample_indices, dtype=np.int64)
    if (
        video_ids_all.shape != (config["samples"], 4)
        or state_all.shape != (config["samples"], 4, 16)
        or action_all.shape != (config["samples"], 12)
        or stage_all.shape != (config["samples"],)
        or video_features_all.ndim != 2
        or video_features_all.shape[1] != 768
    ):
        raise ValueError("feature/target arrays do not align with the frozen row count")
    video_features = video_features_all[video_ids_all[train_index_array, -1]]
    state = state_all[train_index_array]
    action = action_all[train_index_array]
    stage = stage_all[train_index_array]
    indexed_train_video = video_features_all[video_ids_all[train_index_array]]
    train_arrays = (video_features, state, action, indexed_train_video)
    if not all(np.isfinite(array).all() for array in train_arrays):
        raise ValueError("train-only data contains non-finite values")

    task_results: dict[str, Any] = defaultdict(dict)
    for horizon in HORIZONS_FRAMES:
        pairs = match_horizon_pairs(rows, horizon)
        summary = _summarize_pairs(rows, pairs, state, action, stage, video_features)
        task_results[str(horizon)] = summary
    return {
        "schema_version": 1,
        "scope": "frozen RoboCasa pretrain TRAIN rows only; no model fit or validation metric",
        "split_hash": config["split_hash"],
        "sample_config_sha256": hashes["sample_config_sha256"],
        "sample_records_sha256": hashes["sample_records_sha256"],
        "feature_records_sha256": hashes["feature_records_sha256"],
        "feature_cache_sha256": hashes["feature_cache_sha256"],
        "targets_and_inputs_npz_sha256": target_array_sha256,
        "train_sample_count": len(rows),
        "train_episode_count": len({(row["task"], row["episode_index"]) for row in rows}),
        "train_scene_group_count": len({row["scene_group"] for row in rows}),
        "source_query_step_frames": int(config["query_step_frames"]),
        "video_fps": int(config["video_fps"]),
        "horizon_results_by_frames": dict(task_results),
        "validation_labels_used_for_selection": False,
        "data_cache_contains_validation_rows_but_only_train_indices_are_summarized": True,
        "sealed_audit_accessed": False,
        "generated_utc": datetime.now(UTC).isoformat(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = audit(args.samples, args.features)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "horizons": result["horizon_results_by_frames"]}))


if __name__ == "__main__":
    main()
