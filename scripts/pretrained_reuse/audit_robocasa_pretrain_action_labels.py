"""Audit RoboCasa pretraining action-label distributions without decoding media."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

EXPECTED_SOURCE_REVISION = "e1e5355827e76b937255d252d053017e9a225bbd"
ACTION_DIMS = 12
SAMPLE_STEP_FRAMES = 20
QUERY_START_FRAME = 60
FUTURE_OFFSET_FRAMES = 20


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def action_dimension_groups(modality_metadata: dict[str, Any]) -> list[str]:
    action_fields = modality_metadata.get("action")
    if not isinstance(action_fields, dict) or not action_fields:
        raise ValueError("modality metadata lacks action field ranges")
    groups: list[str | None] = [None] * ACTION_DIMS
    for name, field in action_fields.items():
        start, end = int(field["start"]), int(field["end"])
        if start < 0 or end > ACTION_DIMS or end <= start:
            raise ValueError("action field range is invalid")
        for index in range(start, end):
            if groups[index] is not None:
                raise ValueError("action field ranges overlap")
            groups[index] = str(name)
    if any(group is None for group in groups):
        raise ValueError("action field ranges do not cover all 12 dimensions")
    return [str(group) for group in groups]


def summarize_action_matrix(values: np.ndarray) -> dict[str, Any]:
    actions = np.asarray(values, dtype=np.float64)
    if actions.ndim != 2 or actions.shape[1] != ACTION_DIMS or actions.shape[0] == 0:
        raise ValueError("actions must be a nonempty [rows, 12] matrix")
    if not np.isfinite(actions).all():
        raise ValueError("action matrix contains non-finite values")
    per_dimension = []
    for index in range(ACTION_DIMS):
        column = actions[:, index]
        unique_values, unique_counts = np.unique(column, return_counts=True)
        adjacent_changes = np.abs(np.diff(column)) > 1e-7
        per_dimension.append(
            {
                "dimension": index,
                "unique_values_exact": int(unique_values.size),
                "value_counts_exact": (
                    {
                        repr(float(value)): int(count)
                        for value, count in zip(unique_values, unique_counts, strict=True)
                    }
                    if unique_values.size <= 8
                    else None
                ),
                "mean": float(column.mean()),
                "std": float(column.std()),
                "min": float(column.min()),
                "max": float(column.max()),
                "zero_fraction_abs_le_1e_7": float(np.mean(np.abs(column) <= 1e-7)),
                "saturated_fraction_abs_ge_0_999": float(np.mean(np.abs(column) >= 0.999)),
                "adjacent_change_count": int(adjacent_changes.sum()),
                "adjacent_change_fraction": (
                    float(adjacent_changes.mean()) if adjacent_changes.size else None
                ),
            }
        )
    return {
        "rows": int(actions.shape[0]),
        "unique_full_vectors_exact": int(np.unique(actions, axis=0).shape[0]),
        "adjacent_pairs": max(0, int(actions.shape[0]) - 1),
        "adjacent_pairs_identical_all_dimensions": int(
            np.all(np.isclose(np.diff(actions, axis=0), 0.0, atol=1e-7, rtol=0), axis=1).sum()
        ),
        "dimensions": per_dimension,
    }


def summarize_episode(rows: dict[str, list[Any]]) -> dict[str, Any]:
    episode_ids = set(rows.get("episode_index", []))
    if len(episode_ids) != 1:
        raise ValueError("episode_index is not constant within an episode")
    frame_indices = rows.get("frame_index", [])
    if frame_indices != list(range(len(frame_indices))):
        raise ValueError("frame indices are not contiguous from zero")
    actions = np.asarray(rows["action"], dtype=np.float64)
    if actions.shape != (len(frame_indices), ACTION_DIMS):
        raise ValueError("action row count or dimension mismatch")
    if not np.isfinite(actions).all():
        raise ValueError("action data contains non-finite values")
    sampled_queries = np.arange(
        QUERY_START_FRAME,
        max(QUERY_START_FRAME, len(actions) - FUTURE_OFFSET_FRAMES),
        SAMPLE_STEP_FRAMES,
    )
    sampled_actions = actions[sampled_queries]
    stage_values = rows.get("annotation.human.subtask_stage")
    if stage_values is None:
        stage_summary = {"frame_count": 0, "stage_count": 0, "transition_count": 0}
    else:
        stages = [None if value is None else int(value) for value in stage_values]
        present = [value for value in stages if value is not None]
        transitions = sum(
            left != right
            for left, right in zip(stages[:-1], stages[1:], strict=True)
            if left is not None and right is not None
        )
        stage_summary = {
            "frame_count": len(present),
            "stage_count": len(set(present)),
            "transition_count": int(transitions),
            "sampled_query_label_count": int(
                sum(stages[index] is not None for index in sampled_queries)
            ),
        }
    return {
        "episode_index": int(next(iter(episode_ids))),
        "frames": len(frame_indices),
        "task_description_ids": sorted(
            set(
                int(value)
                for value in rows.get("annotation.human.task_description", [])
                if value is not None
            )
        ),
        "actions_20hz": actions,
        "actions_sampled_1hz": sampled_actions,
        "stage": stage_summary,
    }


def _load_action_dimension_groups(archive: tarfile.TarFile) -> tuple[list[str], str]:
    member = archive.extractfile("lerobot/meta/modality.json")
    if member is None:
        raise ValueError("missing lerobot/meta/modality.json")
    raw = member.read()
    return action_dimension_groups(json.loads(raw.decode("utf-8"))), hashlib.sha256(raw).hexdigest()


def _load_table(archive: tarfile.TarFile, task: str, episode_index: int) -> dict[str, list[Any]]:
    import pyarrow.parquet as pq

    member = f"lerobot/data/chunk-000/episode_{episode_index:06d}.parquet"
    stream = archive.extractfile(member)
    if stream is None:
        raise ValueError(f"missing {task}/{member}")
    table = pq.read_table(stream)
    return table.to_pydict()


def _combine_matrices(matrices: list[np.ndarray]) -> np.ndarray:
    if not matrices:
        return np.empty((0, ACTION_DIMS), dtype=np.float64)
    return np.concatenate(matrices, axis=0)


def audit(
    manifest_path: Path,
    archives: dict[str, Path],
    *,
    source_revision: str = EXPECTED_SOURCE_REVISION,
) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("source_repository_revision") != source_revision:
        raise ValueError("unexpected RoboCasa source revision")
    expected = {row["task"]: row for row in manifest["archive_receipts"]}
    manifest_rows = manifest["episodes"]
    tasks = sorted(archives)
    if set(tasks) != set(expected):
        raise ValueError("archive task set must exactly match frozen manifest task set")
    grouped_episodes: dict[str, list[dict[str, Any]]] = defaultdict(list)
    episode_keys = [(str(row["task"]), int(row["episode_index"])) for row in manifest_rows]
    if len(episode_keys) != len(set(episode_keys)):
        raise ValueError("frozen split manifest contains duplicate task/episode rows")
    for row in manifest_rows:
        if row["task"] not in archives:
            raise ValueError("manifest contains an unprovided task")
        grouped_episodes[row["task"]].append(row)
    all_scene_ids = {row["scene_group"] for row in manifest_rows}
    scene_splits: dict[str, set[str]] = defaultdict(set)
    for row in manifest_rows:
        scene_splits[str(row["scene_group"])].add(str(row["split"]))
    if any(len(splits) != 1 for splits in scene_splits.values()):
        raise ValueError("scene group crosses frozen train/validation splits")

    results: dict[str, Any] = {}
    for task, path in sorted(archives.items()):
        receipt = expected[task]
        archive_hash = sha256_file(path)
        if archive_hash != receipt["sha256"]:
            raise ValueError(f"archive SHA-256 mismatch for {task}")
        selected = grouped_episodes[task]
        train_rows = [row for row in selected if row["split"] == "train"]
        validation_rows = [row for row in selected if row["split"] == "validation"]
        train_actions: list[np.ndarray] = []
        train_sampled_actions: list[np.ndarray] = []
        task_stage = Counter()
        task_description_ids: set[int] = set()
        episode_lengths = []
        train_episode_scene_groups: set[str] = set()
        seen_episodes: set[int] = set()
        action_groups: list[str] | None = None
        action_metadata_sha256: str | None = None
        with tarfile.open(path, "r") as tar:
            action_groups, action_metadata_sha256 = _load_action_dimension_groups(tar)
            for episode_row in train_rows:
                episode = summarize_episode(
                    _load_table(tar, task, int(episode_row["episode_index"]))
                )
                if episode["episode_index"] != int(episode_row["episode_index"]):
                    raise ValueError("episode index differs from frozen manifest")
                episode_lengths.append(episode["frames"])
                seen_episodes.add(episode["episode_index"])
                task_description_ids.update(episode["task_description_ids"])
                task_stage.update(
                    {
                        str(key): int(value)
                        for key, value in episode["stage"].items()
                        if key in {"frame_count", "sampled_query_label_count", "transition_count"}
                    }
                )
                train_actions.append(episode.pop("actions_20hz"))
                train_sampled_actions.append(episode.pop("actions_sampled_1hz"))
                train_episode_scene_groups.add(str(episode_row["scene_group"]))
                # Ensure no raw trajectory or text fields reach the result record.
                episode.pop("actions_20hz", None)
                episode.pop("actions_sampled_1hz", None)
        if seen_episodes != {int(row["episode_index"]) for row in train_rows}:
            raise ValueError(f"episode inventory mismatch for {task}")
        train_full = _combine_matrices(train_actions)
        train_sampled = _combine_matrices(train_sampled_actions)
        results[task] = {
            "archive_sha256": archive_hash,
            "archive_bytes": path.stat().st_size,
            "episodes": len(selected),
            "train_episodes": len(train_rows),
            "validation_episodes_from_frozen_split_manifest_only": len(validation_rows),
            "train_scene_groups": len(train_episode_scene_groups),
            "validation_scene_groups": len({str(row["scene_group"]) for row in validation_rows}),
            "task_description_id_count": len(task_description_ids),
            "action_dimension_groups": action_groups,
            "action_modality_metadata_sha256": action_metadata_sha256,
            "episode_length_frames_min_median_max": [
                int(min(episode_lengths)),
                int(np.median(episode_lengths)),
                int(max(episode_lengths)),
            ],
            "train_actions_20hz": summarize_action_matrix(train_full),
            "train_action_targets_1hz": summarize_action_matrix(train_sampled),
            "simulator_stage_annotation": {
                **{
                    key: int(task_stage.get(key, 0))
                    for key in ("frame_count", "sampled_query_label_count", "transition_count")
                },
                "source_scope": "TRAIN Parquet only",
                "origin": "publisher simulator-derived annotation; not human correctness judgment",
            },
        }
    return {
        "schema_version": 1,
        "diagnostic": "read_only_RoboCasa_train_action_label_quality",
        "source_revision": source_revision,
        "split_manifest_sha256": sha256_file(manifest_path),
        "scene_groups_total": len(all_scene_ids),
        "scene_groups_crossing_splits": 0,
        "tasks": results,
        "model_loaded": False,
        "media_decoded": False,
        "training_performed": False,
        "validation_metrics_used_for_selection": False,
        "sealed_audit_accessed": False,
    }


def _parse_archive(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("archive must be TASK=PATH")
    task, raw_path = value.split("=", 1)
    if not task or not raw_path:
        raise argparse.ArgumentTypeError("archive must be TASK=PATH")
    return task, Path(raw_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--archive", type=_parse_archive, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    archives = dict(args.archive)
    if len(archives) != len(args.archive):
        raise ValueError("duplicate --archive task")
    result = audit(args.manifest, archives)
    result["script_sha256"] = sha256_file(Path(__file__))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "scene_groups": result["scene_groups_total"],
                "tasks": sorted(result["tasks"]),
            }
        )
    )


if __name__ == "__main__":
    main()
