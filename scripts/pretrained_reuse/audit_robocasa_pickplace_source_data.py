"""Train-archive metadata, action-label and group-split audit for RoboCasa."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

EXPECTED_SOURCE_REVISION = "e1e5355827e76b937255d252d053017e9a225bbd"
CAMERA_KEYS = (
    "observation.images.robot0_agentview_left",
    "observation.images.robot0_agentview_right",
    "observation.images.robot0_eye_in_hand",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_stream(stream: Any) -> str:
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def _parse_archive(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("archive must be TASK=PATH")
    task, raw_path = value.split("=", 1)
    if not task or not raw_path:
        raise argparse.ArgumentTypeError("archive must be TASK=PATH")
    return task, Path(raw_path)


def _safe_members(archive: tarfile.TarFile) -> dict[str, tarfile.TarInfo]:
    members: dict[str, tarfile.TarInfo] = {}
    for member in archive.getmembers():
        path = PurePosixPath(member.name)
        if path.is_absolute() or ".." in path.parts or "\\" in member.name:
            raise ValueError(f"unsafe archive member path: {member.name}")
        if member.name in members:
            raise ValueError(f"duplicate archive member: {member.name}")
        if not member.isfile() and not member.isdir():
            raise ValueError(f"non-regular archive member: {member.name}")
        members[member.name] = member
    return members


def _read_json_member(archive: tarfile.TarFile, name: str) -> Any:
    stream = archive.extractfile(name)
    if stream is None:
        raise ValueError(f"missing archive member: {name}")
    return json.loads(stream.read().decode("utf-8"))


def _jsonl_member(archive: tarfile.TarFile, name: str) -> list[dict[str, Any]]:
    stream = archive.extractfile(name)
    if stream is None:
        raise ValueError(f"missing archive member: {name}")
    return [json.loads(line) for line in stream.read().decode("utf-8").splitlines() if line]


def deterministic_scene_split(
    scene_groups: list[str], *, seed: int = 17, validation_fraction: float = 0.2
) -> dict[str, str]:
    """Assign complete layout/style scene groups with a stable hash ordering."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between zero and one")
    if len(scene_groups) != len(set(scene_groups)):
        raise ValueError("scene group list must be unique")
    if len(scene_groups) < 2:
        raise ValueError("at least two scene groups are required")
    ordered = sorted(
        scene_groups,
        key=lambda group: hashlib.sha256(
            f"seed{seed}:robocasa-pickplace-cross-task-v1:{group}".encode()
        ).hexdigest(),
    )
    validation_count = min(len(ordered) - 1, max(1, int(round(len(ordered) * validation_fraction))))
    validation = set(ordered[:validation_count])
    return {group: "validation" if group in validation else "train" for group in scene_groups}


def deterministic_stratified_scene_split(
    group_strata: dict[str, set[str]],
    *,
    seed: int = 17,
    validation_fraction: float = 0.2,
) -> dict[str, str]:
    """Greedily balance task/instruction strata without splitting scene groups.

    Strata must come from metadata only. Each group contributes once to every
    task/instruction pair represented in that scene, regardless of episode count.
    Rare strata receive more weight so they are less likely to disappear from one
    side solely because of a hash partition.
    """
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between zero and one")
    if len(group_strata) < 2 or any(not strata for strata in group_strata.values()):
        raise ValueError("at least two groups with non-empty strata are required")

    totals: dict[str, int] = defaultdict(int)
    for strata in group_strata.values():
        for stratum in strata:
            totals[stratum] += 1
    targets = {stratum: count * validation_fraction for stratum, count in totals.items()}
    weights = {stratum: 1.0 / count for stratum, count in totals.items()}

    def tie_key(group: str) -> str:
        payload = f"seed{seed}:robocasa-pickplace-stratified-v1:{group}".encode()
        return hashlib.sha256(payload).hexdigest()

    # Place groups carrying rare strata first; seeded hashes break exact ties.
    ordered = sorted(
        group_strata,
        key=lambda group: (
            min(totals[stratum] for stratum in group_strata[group]),
            tie_key(group),
        ),
    )
    validation: set[str] = set()
    current: dict[str, int] = defaultdict(int)
    desired_group_count = min(
        len(ordered) - 1, max(1, int(round(len(ordered) * validation_fraction)))
    )
    for index, group in enumerate(ordered):
        remaining_slots = desired_group_count - len(validation)
        remaining_groups = len(ordered) - index
        if remaining_slots <= 0:
            break
        if remaining_slots >= remaining_groups:
            choose_validation = True
        else:
            before = sum(
                weights[stratum] * (current[stratum] - targets[stratum]) ** 2 for stratum in totals
            )
            after = sum(
                weights[stratum]
                * (current[stratum] + (stratum in group_strata[group]) - targets[stratum]) ** 2
                for stratum in totals
            )
            # Keep global group count fixed while minimizing metadata imbalance.
            choose_validation = after < before
            if remaining_slots == 1:
                choose_validation = True
            elif remaining_slots == remaining_groups - 1:
                choose_validation = False
        if choose_validation:
            validation.add(group)
            for stratum in group_strata[group]:
                current[stratum] += 1
    if len(validation) != desired_group_count:
        raise AssertionError("stratified split failed to assign the target group count")
    return {group: "validation" if group in validation else "train" for group in group_strata}


def _episode_rows(archive: tarfile.TarFile, task: str, episode_index: int) -> dict[str, list[Any]]:
    import pyarrow.parquet as pq

    member = f"lerobot/data/chunk-000/episode_{episode_index:06d}.parquet"
    stream = archive.extractfile(member)
    if stream is None:
        raise ValueError(f"missing {task}/{member}")
    table = pq.read_table(stream)
    return table.to_pydict()


def audit_archives(
    archives: dict[str, Path],
    *,
    seed: int = 17,
    validation_fraction: float = 0.2,
    source_revision: str = EXPECTED_SOURCE_REVISION,
) -> dict[str, Any]:
    if source_revision != EXPECTED_SOURCE_REVISION:
        raise ValueError("unexpected RoboCasa source revision")
    if not archives or len(archives) != len(set(archives)):
        raise ValueError("provide at least one uniquely named task archive")

    tasks_data: dict[str, dict[str, Any]] = {}
    all_groups: set[str] = set()
    scene_to_tasks: dict[str, set[str]] = defaultdict(set)
    group_strata: dict[str, set[str]] = defaultdict(set)
    video_hashes: dict[str, str] = {}
    instruction_hashes: set[str] = set()

    # Freeze groups from metadata before reading any action or state values.
    for task, path in sorted(archives.items()):
        if not path.is_file():
            raise FileNotFoundError(path)
        archive_hash = sha256_file(path)
        with tarfile.open(path, "r") as archive:
            members = _safe_members(archive)
            info = _read_json_member(archive, "lerobot/meta/info.json")
            if info.get("fps") != 20 or int(info.get("total_episodes", 0)) < 1:
                raise ValueError(f"unexpected dataset info for {task}")
            episodes = _jsonl_member(archive, "lerobot/meta/episodes.jsonl")
            task_rows = _jsonl_member(archive, "lerobot/meta/tasks.jsonl")
            task_map = {int(row["task_index"]): str(row["task"]) for row in task_rows}
            if len(task_map) != len(task_rows):
                raise ValueError(f"duplicate task index in {task}")
            expected_indices = {int(row["episode_index"]) for row in episodes}
            if len(expected_indices) != len(episodes):
                raise ValueError(f"duplicate episode metadata in {task}")
            if len(episodes) != int(info["total_episodes"]):
                raise ValueError(f"episode count differs from info.json in {task}")
            action_metadata = _read_json_member(archive, "lerobot/meta/modality.json").get(
                "action", {}
            )
            dimension_groups: list[str | None] = [None] * 12
            for name, field in action_metadata.items():
                start, end = int(field["start"]), int(field["end"])
                if start < 0 or end > 12 or end <= start:
                    raise ValueError(f"invalid action dimension range in {task}: {name}")
                for index in range(start, end):
                    if dimension_groups[index] is not None:
                        raise ValueError(f"overlapping action dimension range in {task}: {name}")
                    dimension_groups[index] = str(name)
            if any(name is None for name in dimension_groups):
                raise ValueError(f"action metadata does not cover 12 dimensions: {task}")

            episode_summaries = []
            for metadata in episodes:
                episode_index = int(metadata["episode_index"])
                scene_path = f"lerobot/extras/episode_{episode_index:06d}/ep_meta.json"
                env_meta = _read_json_member(archive, scene_path)
                layout_id = env_meta.get("layout_id")
                style_id = env_meta.get("style_id")
                if layout_id is None or style_id is None:
                    raise ValueError(f"missing layout/style scene identity: {task}/{episode_index}")
                instruction_list = metadata.get("tasks", [])
                if len(instruction_list) != 1:
                    raise ValueError(
                        f"episode metadata must contain one instruction: {task}/{episode_index}"
                    )
                instruction = str(instruction_list[0])
                instruction_hash = hashlib.sha256(instruction.encode()).hexdigest()
                instruction_hashes.add(instruction_hash)
                video_hashes_for_episode = {}
                for camera in CAMERA_KEYS:
                    video_name = (
                        f"lerobot/videos/chunk-000/{camera}/episode_{episode_index:06d}.mp4"
                    )
                    if video_name not in members or members[video_name].size <= 0:
                        raise ValueError(
                            "missing/empty synchronized camera stream: "
                            f"{task}/{episode_index}/{camera}"
                        )
                    video_stream = archive.extractfile(video_name)
                    if video_stream is None:
                        raise ValueError(f"cannot read video member: {video_name}")
                    video_hash = _sha256_stream(video_stream)
                    media_identity = f"{task}:{video_name}"
                    if video_hash in video_hashes and video_hashes[video_hash] != media_identity:
                        raise ValueError(f"duplicate video content across records: {video_name}")
                    video_hashes[video_hash] = media_identity
                    video_hashes_for_episode[camera] = video_hash

                parquet_name = f"lerobot/data/chunk-000/episode_{episode_index:06d}.parquet"
                if parquet_name not in members:
                    raise ValueError(f"missing episode Parquet member: {task}/{episode_index}")
                if int(metadata["length"]) <= 0:
                    raise ValueError(f"empty episode: {task}/{episode_index}")
                group_key = f"{layout_id}:{style_id}"
                all_groups.add(group_key)
                scene_to_tasks[group_key].add(task)
                group_strata[group_key].add(f"{task}:{instruction_hash}")
                episode_summaries.append(
                    {
                        "episode_index": episode_index,
                        "frames": int(metadata["length"]),
                        "scene_group": group_key,
                        "instruction_sha256": instruction_hash,
                        "instruction": instruction,
                        "task_name": task,
                        "parquet_member": parquet_name,
                        "camera_video_sha256": video_hashes_for_episode,
                    }
                )
            tasks_data[task] = {
                "archive_bytes": path.stat().st_size,
                "archive_sha256": archive_hash,
                "fps": int(info["fps"]),
                "total_episodes": len(episodes),
                "total_frames": int(info["total_frames"]),
                "task_ids": sorted(task_map),
                "task_text_by_id": {str(key): value for key, value in task_map.items()},
                "action_dimension_groups": dimension_groups,
                "episodes": episode_summaries,
            }

    split_by_group = deterministic_stratified_scene_split(
        dict(group_strata), seed=seed, validation_fraction=validation_fraction
    )
    for task_data in tasks_data.values():
        for episode in task_data["episodes"]:
            episode["split"] = split_by_group[episode["scene_group"]]

    action_stats = {}
    for task, path in sorted(archives.items()):
        matrices = []
        read_frames = 0
        with tarfile.open(path, "r") as archive:
            for episode in tasks_data[task]["episodes"]:
                if episode["split"] != "train":
                    continue
                rows = _episode_rows(archive, task, int(episode["episode_index"]))
                length = int(episode["frames"])
                if len(rows.get("frame_index", [])) != length:
                    raise ValueError(
                        f"Parquet length differs from metadata: {task}/{episode['episode_index']}"
                    )
                if rows["episode_index"] != [int(episode["episode_index"])] * length:
                    raise ValueError(f"episode index mismatch: {task}/{episode['episode_index']}")
                if rows["frame_index"] != list(range(length)):
                    raise ValueError(
                        f"non-contiguous frame indices: {task}/{episode['episode_index']}"
                    )
                task_ids = set(map(int, rows["task_index"]))
                description_ids = set(map(int, rows["annotation.human.task_description"]))
                if len(task_ids) != 1 or len(description_ids) != 1:
                    raise ValueError(
                        "task/instruction changes within episode: "
                        f"{task}/{episode['episode_index']}"
                    )
                action = np.asarray(rows["action"], dtype=np.float64)
                state = np.asarray(rows["observation.state"], dtype=np.float64)
                timestamps = np.asarray(rows["timestamp"], dtype=np.float64)
                if action.shape != (length, 12) or state.shape != (length, 16):
                    raise ValueError(
                        f"unexpected action/state shape: {task}/{episode['episode_index']}"
                    )
                if not np.isfinite(action).all() or not np.isfinite(state).all():
                    raise ValueError(
                        f"non-finite action/state values: {task}/{episode['episode_index']}"
                    )
                if timestamps.shape != (length,) or not np.isfinite(timestamps).all():
                    raise ValueError(f"invalid timestamps: {task}/{episode['episode_index']}")
                if length > 1:
                    timestamp_steps = np.diff(timestamps)
                    if not np.all(timestamp_steps > 0):
                        raise ValueError(
                            "timestamps are not strictly increasing: "
                            f"{task}/{episode['episode_index']}"
                        )
                    if not np.allclose(timestamp_steps, 0.05, atol=1e-4, rtol=0):
                        raise ValueError(
                            "timestamps are not aligned to 20 Hz: "
                            f"{task}/{episode['episode_index']}"
                        )
                task_text_by_id = tasks_data[task]["task_text_by_id"]
                if str(int(next(iter(task_ids)))) not in task_text_by_id:
                    raise ValueError(
                        f"task ID missing from metadata: {task}/{episode['episode_index']}"
                    )
                description_id = str(int(next(iter(description_ids))))
                if description_id not in task_text_by_id:
                    raise ValueError(
                        f"instruction ID missing from metadata: {task}/{episode['episode_index']}"
                    )
                query_indices = np.arange(60, max(60, length - 20), 20)
                if query_indices.size:
                    matrices.append(action[query_indices])
                read_frames += length
        actions = np.concatenate(matrices, axis=0) if matrices else np.empty((0, 12))
        if actions.shape[0] == 0:
            raise ValueError(f"no train-only 1 Hz action rows for {task}")
        action_stats[task] = {
            "sampled_rows_at_1hz": int(actions.shape[0]),
            "train_parquet_frames_read": read_frames,
            "unique_scene_groups": len(
                {
                    episode["scene_group"]
                    for episode in tasks_data[task]["episodes"]
                    if episode["split"] == "train"
                }
            ),
            "exact_zero_fraction_by_action_dimension": np.mean(
                np.abs(actions) <= 1e-7, axis=0
            ).tolist(),
            "active_fraction_abs_gt_0_05_by_action_dimension": np.mean(
                np.abs(actions) > 0.05, axis=0
            ).tolist(),
            "mean_absolute_action_by_dimension": np.mean(np.abs(actions), axis=0).tolist(),
            "positive_fraction_by_action_dimension": np.mean(actions > 1e-7, axis=0).tolist(),
            "negative_fraction_by_action_dimension": np.mean(actions < -1e-7, axis=0).tolist(),
            "zero_fraction_by_action_dimension": np.mean(np.abs(actions) <= 1e-7, axis=0).tolist(),
            "action_dimension_groups": tasks_data[task]["action_dimension_groups"],
            "unique_train_instruction_count": len(
                {
                    episode["instruction_sha256"]
                    for episode in tasks_data[task]["episodes"]
                    if episode["split"] == "train"
                }
            ),
        }
    group_overlap = {
        group: sorted(tasks) for group, tasks in sorted(scene_to_tasks.items()) if len(tasks) > 1
    }
    split_groups = {
        split: sorted(group for group, assigned in split_by_group.items() if assigned == split)
        for split in ("train", "validation")
    }
    manifest_rows = sorted(
        [
            {
                "task": task,
                "episode_index": int(episode["episode_index"]),
                "scene_group": episode["scene_group"],
                "split": episode["split"],
                "instruction_sha256": episode["instruction_sha256"],
            }
            for task, data in tasks_data.items()
            for episode in data["episodes"]
        ],
        key=lambda row: (row["task"], row["episode_index"]),
    )
    split_manifest_json = json.dumps(manifest_rows, sort_keys=True, separators=(",", ":"))
    return {
        "schema_version": 1,
        "source_repository": "robocasa/robocasa",
        "source_revision": source_revision,
        "source_license": (
            "upstream README states CC BY 4.0 for dataset/assets; "
            "third-party asset provenance remains separate"
        ),
        "scope": (
            "pretrain-human archives only; no target archive read; "
            "media streams were hashed but not decoded"
        ),
        "seed": seed,
        "validation_fraction": validation_fraction,
        "split_policy": "seeded-greedy-task-instruction-stratification-by-layout-style-group-v1",
        "tasks": tasks_data,
        "unique_instruction_count": len(instruction_hashes),
        "unique_video_stream_hashes": len(video_hashes),
        "cross_task_scene_group_count": len(group_overlap),
        "cross_task_scene_groups": group_overlap,
        "unique_scene_group_count": len(all_groups),
        "split_scene_group_count": {split: len(groups) for split, groups in split_groups.items()},
        "split_group_ids": split_groups,
        "split_manifest_rows": manifest_rows,
        "split_manifest_sha256": hashlib.sha256(split_manifest_json.encode()).hexdigest(),
        "train_only_action_statistics": action_stats,
        "training_performed": False,
        "model_loaded": False,
        "sealed_or_target_data_accessed": False,
        "validation_labels_used_for_selection": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", action="append", type=_parse_archive, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    archives = dict(args.archive)
    if len(archives) != len(args.archive):
        raise ValueError("duplicate task archive argument")
    result = audit_archives(archives, seed=args.seed, validation_fraction=args.validation_fraction)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "tasks": sorted(archives),
                "episodes": sum(row["total_episodes"] for row in result["tasks"].values()),
                "scene_groups": result["unique_scene_group_count"],
                "validation_scene_groups": result["split_scene_group_count"]["validation"],
                "unique_videos": result["unique_video_stream_hashes"],
                "split_manifest_sha256": result["split_manifest_sha256"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
