"""Audit integrity, labels, scene groups, and media overlap in a RoboCasa LeRobot tar."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import tarfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_member(archive: tarfile.TarFile, member: tarfile.TarInfo) -> str:
    source = archive.extractfile(member)
    if source is None:
        raise ValueError(f"cannot read archive member {member.name}")
    digest = hashlib.sha256()
    for chunk in iter(lambda: source.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def scene_group(metadata: dict[str, Any]) -> str:
    layout_id = metadata.get("layout_id")
    style_id = metadata.get("style_id")
    if layout_id is None or style_id is None:
        raise ValueError("episode metadata must include layout_id and style_id")
    return f"{layout_id}:{style_id}"


def unsafe_member_names(names: list[str]) -> list[str]:
    return sorted(
        name
        for name in names
        if (
            name.startswith("/")
            or "\\" in name
            or ".." in PurePosixPath(name).parts
        )
    )


def _read_json(archive: tarfile.TarFile, name: str) -> dict[str, Any]:
    source = archive.extractfile(name)
    if source is None:
        raise ValueError(f"missing archive member {name}")
    return json.load(source)


def _read_jsonl(archive: tarfile.TarFile, name: str) -> list[dict[str, Any]]:
    source = archive.extractfile(name)
    if source is None:
        raise ValueError(f"missing archive member {name}")
    return [json.loads(line) for line in source.read().decode("utf-8").splitlines() if line]


def _fixed_values(table: Any, column: str) -> np.ndarray:
    array = table[column].combine_chunks()
    return np.asarray(
        array.values.to_numpy(zero_copy_only=False), dtype=np.float64
    ).reshape(table.num_rows, -1)


def summarize_identity(path: Path, *, hash_videos: bool = True) -> dict[str, Any]:
    """Read only episode metadata and video bytes for prior-source overlap checks."""
    with tarfile.open(path, "r:") as archive:
        members = archive.getmembers()
        bad_names = unsafe_member_names([member.name for member in members])
        if bad_names:
            raise ValueError(f"archive contains unsafe paths: {bad_names[:3]}")
        groups: dict[str, str] = {}
        video_hashes: set[str] = set()
        video_count = 0
        for member in members:
            if member.name.startswith("lerobot/extras/episode_") and member.name.endswith(
                "/ep_meta.json"
            ):
                episode = PurePosixPath(member.name).parent.name.removeprefix("episode_")
                groups[episode] = scene_group(_read_json(archive, member.name))
            elif hash_videos and member.name.endswith(".mp4"):
                video_hashes.add(sha256_member(archive, member))
                video_count += 1
            elif member.name.endswith(".mp4"):
                video_count += 1
        return {
            "archive": str(path),
            "archive_bytes": path.stat().st_size,
            "scene_groups": groups,
            "unique_scene_group_count": len(set(groups.values())),
            "video_file_count": video_count,
            "video_sha256s": sorted(video_hashes),
        }


def summarize_archive(path: Path) -> dict[str, Any]:
    """Validate aligned episode metadata, parquet rows, and per-episode video files."""
    import pyarrow.parquet as pq

    with tarfile.open(path, "r:") as archive:
        members = archive.getmembers()
        names = [member.name for member in members]
        if len(names) != len(set(names)):
            raise ValueError("archive contains duplicate member paths")
        bad_names = unsafe_member_names(names)
        if bad_names:
            raise ValueError(f"archive contains unsafe paths: {bad_names[:3]}")

        member_by_name = {member.name: member for member in members}
        info = _read_json(archive, "lerobot/meta/info.json")
        modality = _read_json(archive, "lerobot/meta/modality.json")
        tasks = _read_jsonl(archive, "lerobot/meta/tasks.jsonl")
        episodes = _read_jsonl(archive, "lerobot/meta/episodes.jsonl")
        task_names = {int(row["task_index"]): str(row["task"]) for row in tasks}
        episode_lengths = {
            str(int(row["episode_index"])).zfill(6): int(row["length"]) for row in episodes
        }

        episode_metadata: dict[str, dict[str, Any]] = {}
        for member in members:
            if member.name.startswith("lerobot/extras/episode_") and member.name.endswith(
                "/ep_meta.json"
            ):
                episode = PurePosixPath(member.name).parent.name.removeprefix("episode_")
                episode_metadata[episode] = _read_json(archive, member.name)
        scene_groups = {
            episode: scene_group(metadata) for episode, metadata in episode_metadata.items()
        }

        description_counts: Counter[int] = Counter()
        task_name_counts: Counter[int] = Counter()
        reward_counts: Counter[str] = Counter()
        done_counts: Counter[str] = Counter()
        episode_rows: list[dict[str, Any]] = []
        parquet_names = sorted(
            name
            for name in names
            if name.startswith("lerobot/data/") and name.endswith(".parquet")
        )
        required = {
            "annotation.human.task_description",
            "annotation.human.task_name",
            "observation.state",
            "action",
            "next.reward",
            "next.done",
            "timestamp",
            "frame_index",
        }

        for name in parquet_names:
            episode = PurePosixPath(name).stem.removeprefix("episode_")
            member = member_by_name[name]
            source = archive.extractfile(member)
            if source is None:
                raise ValueError(f"cannot read archive member {name}")
            table = pq.read_table(io.BytesIO(source.read()))
            missing = sorted(required - set(table.column_names))
            if missing:
                raise ValueError(f"{name} is missing columns: {missing}")

            descriptions = np.asarray(
                table["annotation.human.task_description"].to_numpy(), dtype=np.int64
            )
            stages = np.asarray(table["annotation.human.task_name"].to_numpy(), dtype=np.int64)
            description_counts.update(map(int, descriptions))
            task_name_counts.update(map(int, stages))

            states = _fixed_values(table, "observation.state")
            actions = _fixed_values(table, "action")
            rewards = np.asarray(
                table["next.reward"].combine_chunks().to_numpy(zero_copy_only=False),
                dtype=np.float64,
            )
            dones = np.asarray(table["next.done"].combine_chunks().to_pylist(), dtype=bool)
            timestamps = np.asarray(
                table["timestamp"].combine_chunks().to_numpy(), dtype=np.float64
            )
            frame_indices = np.asarray(
                table["frame_index"].combine_chunks().to_numpy(), dtype=np.int64
            )
            reward_counts.update(map(str, rewards.tolist()))
            done_counts.update(map(str, dones.tolist()))
            group = scene_groups.get(episode)
            if group is None:
                raise ValueError(f"parquet episode {episode} has no ep_meta.json")
            episode_rows.append(
                {
                    "episode": episode,
                    "row_count": table.num_rows,
                    "manifest_length": episode_lengths.get(episode),
                    "scene_group": group,
                    "description_ids": dict(Counter(map(int, descriptions))),
                    "task_name_ids": dict(Counter(map(int, stages))),
                    "state_finite": bool(np.isfinite(states).all()),
                    "action_finite": bool(np.isfinite(actions).all()),
                    "reward_finite": bool(np.isfinite(rewards).all()),
                    "nonzero_reward_count": int(np.count_nonzero(rewards)),
                    "done_count": int(dones.sum()),
                    "timestamps_strict": bool(
                        np.isfinite(timestamps).all() and np.all(np.diff(timestamps) > 0)
                    ),
                    "frame_indices_contiguous": bool(
                        len(frame_indices) > 0
                        and np.array_equal(
                            frame_indices,
                            np.arange(frame_indices[0], frame_indices[0] + len(frame_indices)),
                        )
                    ),
                }
            )

        videos_by_episode: dict[str, list[str]] = defaultdict(list)
        camera_counts: Counter[str] = Counter()
        video_bytes_by_camera: Counter[str] = Counter()
        video_hash_counts: Counter[str] = Counter()
        for member in members:
            if not member.name.endswith(".mp4"):
                continue
            parts = PurePosixPath(member.name).parts
            episode_part = next((part for part in parts if part.startswith("episode_")), None)
            camera_part = next(
                (part for part in parts if part.startswith("observation.images.")), "UNKNOWN"
            )
            if episode_part is None:
                continue
            episode = episode_part.removeprefix("episode_").removesuffix(".mp4")
            camera = camera_part.removeprefix("observation.images.")
            videos_by_episode[episode].append(camera)
            camera_counts[camera] += 1
            video_bytes_by_camera[camera] += member.size
            video_hash_counts[sha256_member(archive, member)] += 1

        all_episode_ids = set(episode_lengths)
        parquet_episode_ids = {
            PurePosixPath(name).stem.removeprefix("episode_") for name in parquet_names
        }
        metadata_episode_ids = set(episode_metadata)
        video_episode_ids = set(videos_by_episode)
        expected_cameras = {
            key.removeprefix("observation.images.")
            for key in modality.get("video", {})
        }
        video_camera_mismatches = {
            episode: sorted(set(cameras) ^ expected_cameras)
            for episode, cameras in videos_by_episode.items()
            if set(cameras) != expected_cameras or len(cameras) != len(expected_cameras)
        }
        groups = set(scene_groups.values())
        return {
            "archive": str(path),
            "archive_bytes": path.stat().st_size,
            "member_count": len(members),
            "uncompressed_member_bytes": sum(member.size for member in members),
            "unsafe_member_paths": bad_names,
            "info": info,
            "modality": modality,
            "tasks": tasks,
            "episode_manifest_count": len(episodes),
            "episode_metadata_count": len(episode_metadata),
            "parquet_episode_count": len(parquet_names),
            "episode_ids_missing_metadata": sorted(all_episode_ids - metadata_episode_ids),
            "episode_ids_missing_parquet": sorted(all_episode_ids - parquet_episode_ids),
            "episode_ids_missing_video": sorted(all_episode_ids - video_episode_ids),
            "episode_ids_extra_video": sorted(video_episode_ids - all_episode_ids),
            "video_camera_mismatches": video_camera_mismatches,
            "episode_ids_extra_metadata": sorted(metadata_episode_ids - all_episode_ids),
            "scene_group_count": len(groups),
            "scene_group_episode_counts": dict(Counter(scene_groups.values())),
            "frame_count": sum(row["row_count"] for row in episode_rows),
            "description_id_counts": dict(description_counts),
            "description_text_counts": {
                task_names[index]: count for index, count in description_counts.items()
            },
            "task_name_id_counts": dict(task_name_counts),
            "task_name_text_counts": {
                task_names[index]: count for index, count in task_name_counts.items()
            },
            "reward_step_counts": dict(reward_counts),
            "done_step_counts": dict(done_counts),
            "all_parquet_lengths_match_manifest": all(
                row["row_count"] == row["manifest_length"] for row in episode_rows
            ),
            "parquet_episode_ids_match_manifest": parquet_episode_ids == all_episode_ids,
            "episode_metadata_ids_match_manifest": metadata_episode_ids == all_episode_ids,
            "video_episode_ids_match_manifest": video_episode_ids == all_episode_ids,
            "frame_count_matches_info": sum(row["row_count"] for row in episode_rows)
            == int(info.get("total_frames", -1)),
            "video_camera_layout_matches_manifest": not video_camera_mismatches,
            "all_state_values_finite": all(row["state_finite"] for row in episode_rows),
            "all_action_values_finite": all(row["action_finite"] for row in episode_rows),
            "all_rewards_finite": all(row["reward_finite"] for row in episode_rows),
            "all_timestamps_strict": all(row["timestamps_strict"] for row in episode_rows),
            "all_frame_indices_contiguous": all(
                row["frame_indices_contiguous"] for row in episode_rows
            ),
            "total_nonzero_rewards": sum(row["nonzero_reward_count"] for row in episode_rows),
            "episodes_with_terminal_done": sum(row["done_count"] > 0 for row in episode_rows),
            "video_file_count": sum(camera_counts.values()),
            "video_camera_file_counts": dict(camera_counts),
            "video_bytes_by_camera": dict(video_bytes_by_camera),
            "internal_duplicate_video_hash_count": sum(
                count - 1 for count in video_hash_counts.values() if count > 1
            ),
            "video_sha256s": sorted(video_hash_counts),
            "episode_rows": episode_rows,
        }


def audit_archive(
    current: Path,
    prior_root: Path,
    *,
    expected_sha256: str,
) -> dict[str, Any]:
    current = current.resolve()
    actual_sha256 = sha256_file(current)
    if actual_sha256 != expected_sha256.lower():
        raise ValueError("current archive SHA-256 does not match the pinned hash")
    report = summarize_archive(current)
    current_groups = set(report["scene_group_episode_counts"])
    current_videos = set(report["video_sha256s"])
    prior_rows: list[dict[str, Any]] = []
    group_overlap: dict[str, list[str]] = defaultdict(list)
    prior_video_hashes: set[str] = set()
    prior_archives = sorted(path for path in prior_root.rglob("*.tar") if path.resolve() != current)
    for path in prior_archives:
        identity = summarize_identity(path, hash_videos=True)
        prior_groups = set(identity["scene_groups"].values())
        overlap = sorted(current_groups & prior_groups)
        for group in overlap:
            group_overlap[group].append(str(path))
        hashes = set(identity["video_sha256s"])
        prior_video_hashes.update(hashes)
        prior_rows.append(
            {
                "archive": str(path),
                "archive_bytes": identity["archive_bytes"],
                "episode_metadata_count": len(identity["scene_groups"]),
                "scene_group_count": identity["unique_scene_group_count"],
                "video_file_count": identity["video_file_count"],
                "scene_group_overlap": overlap,
                "exact_video_hash_overlap_count": len(current_videos & hashes),
            }
        )
    report.update(
        {
            "source_archive_sha256": actual_sha256,
            "prior_archives_scanned": prior_rows,
            "prior_archive_count": len(prior_rows),
            "scene_group_overlap_with_prior": dict(sorted(group_overlap.items())),
            "scene_group_overlap_count": len(group_overlap),
            "fresh_scene_groups_after_prior_archive_exclusion": sorted(
                current_groups - set(group_overlap)
            ),
            "fresh_scene_group_count": len(current_groups - set(group_overlap)),
            "prior_unique_video_sha256_count": len(prior_video_hashes),
            "exact_video_hash_overlap_with_prior_count": len(current_videos & prior_video_hashes),
            "status": "DATA_QUALITY_AUDIT_ONLY",
        }
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--prior-root", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {args.output}")
    result = audit_archive(args.archive, args.prior_root, expected_sha256=args.expected_sha256)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    keys = (
        "source_archive_sha256",
        "episode_manifest_count",
        "episode_metadata_count",
        "parquet_episode_count",
        "frame_count",
        "scene_group_count",
        "fresh_scene_group_count",
        "description_text_counts",
        "task_name_text_counts",
        "reward_step_counts",
        "done_step_counts",
        "video_file_count",
        "video_camera_file_counts",
        "exact_video_hash_overlap_with_prior_count",
    )
    print(json.dumps({key: result[key] for key in keys}, indent=2))
    print(f"output_sha256={sha256_file(args.output)}")


if __name__ == "__main__":
    main()
