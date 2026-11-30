"""Audit frozen RoboCasa target archives before features or model inference."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from pathlib import Path
from typing import Any

import numpy as np

from scripts.pretrained_reuse.audit_robocasa_target_archive import (
    _validate_tar_paths,
    instruction_coverage,
)
from scripts.pretrained_reuse.freeze_robocasa_scene_split import _load_episode_groups
from scripts.pretrained_reuse.prepare_robocasa_samples import (
    VIDEO_KEY,
    _episode_table,
    _load_task_map,
)


def _hash_file(path: Path, algorithm: str = "sha256") -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_stream(stream) -> str:
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def _read_json_member(archive: tarfile.TarFile, name: str) -> Any:
    member = archive.extractfile(name)
    if member is None:
        raise ValueError(f"missing archive member: {name}")
    return json.load(member)


def _read_jsonl_member(archive: tarfile.TarFile, name: str) -> list[dict[str, Any]]:
    member = archive.extractfile(name)
    if member is None:
        raise ValueError(f"missing archive member: {name}")
    return [json.loads(line) for line in member.read().decode("utf-8").splitlines() if line.strip()]


def _video_member_name(episode_index: int) -> str:
    return (
        "lerobot/videos/chunk-000/observation.images."
        f"{VIDEO_KEY}/episode_{episode_index:06d}.mp4"
    )


def _parse_task_archive(value: str) -> tuple[str, Path]:
    task, separator, raw_path = value.partition("=")
    if not separator or not task or not raw_path:
        raise ValueError("archive must have form TASK=PATH")
    return task, Path(raw_path)


def validate_episode_roster(episode_ids: list[int], task: str) -> None:
    if len(episode_ids) != len(set(episode_ids)) or sorted(episode_ids) != list(
        range(len(episode_ids))
    ):
        raise ValueError(f"episode IDs are not unique and contiguous for {task}")


def require_source_scene_disjoint(
    target_scenes: set[tuple[int, int]],
    source_scenes: set[tuple[int, int]],
    task: str,
) -> None:
    overlap = target_scenes & source_scenes
    if overlap:
        raise ValueError(f"target/source scene overlap for {task}: {sorted(overlap)}")


def publisher_count_diagnostic(
    episode_count: int, publisher_described_count: int = 500
) -> dict[str, int]:
    """Record a roster discrepancy without filtering or rejecting archive rows."""
    return {
        "episode_count": episode_count,
        "publisher_described_episode_count": publisher_described_count,
        "publisher_count_deviation": episode_count - publisher_described_count,
    }


def validate_instruction_alignment(
    episode_instruction: str,
    frame_instruction: str,
    task: str,
    episode_index: int,
) -> None:
    if episode_instruction != frame_instruction:
        raise ValueError(
            f"episode/frame task instruction mismatch for {task}/{episode_index}"
        )


def validate_timestamps_20hz(
    timestamps: np.ndarray, expected_rows: int, task: str, episode_index: int
) -> None:
    expected = np.arange(expected_rows, dtype=np.float64) / 20.0
    values = np.asarray(timestamps, dtype=np.float64)
    if values.shape != expected.shape or not np.isfinite(values).all():
        raise ValueError(f"invalid timestamp series for {task}/{episode_index}")
    if not np.allclose(values, expected, rtol=0.0, atol=1e-5):
        raise ValueError(
            f"timestamps do not match contiguous 20 Hz frames for {task}/{episode_index}"
        )


def audit_target_task_transfer(
    target_archives: list[tuple[str, Path]],
    source_archives: list[tuple[str, Path]],
    *,
    protocol_path: Path,
    source_split_path: Path,
    source_samples_path: Path,
    source_run_path: Path,
    prior_target_audit_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Validate every target episode and emit a target-only sampling manifest."""
    if output_dir.exists():
        raise FileExistsError(output_dir)
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    source_split = json.loads(source_split_path.read_text(encoding="utf-8"))
    prior_target = json.loads(prior_target_audit_path.read_text(encoding="utf-8"))
    run_config = json.loads((source_run_path / "config.json").read_text(encoding="utf-8"))

    if protocol.get("status") != "protocol_frozen_before_target_acquisition":
        raise ValueError("transfer protocol was not frozen before archive acquisition")
    if protocol.get("source_revision") != "e1e5355827e76b937255d252d053017e9a225bbd":
        raise ValueError("unexpected pinned RoboCasa source revision")
    expected_targets = {row["task"]: row for row in protocol["targets"]}
    target_map = dict(target_archives)
    if len(target_map) != len(target_archives) or set(target_map) != set(expected_targets):
        raise ValueError("target archive task names do not exactly match frozen protocol")
    expected_source = {row["task"]: row for row in source_split["archive_receipts"]}
    source_map = dict(source_archives)
    if len(source_map) != len(source_archives) or set(source_map) != set(expected_source):
        raise ValueError("source archive task names do not match frozen pretraining manifest")

    if run_config.get("source_commit") != "00de4c3987055bd88c52c851bcb28c7a43a0c87b":
        raise ValueError("source run commit differs from frozen model provenance")
    if run_config.get("split_hash") != source_split.get("split_hash"):
        raise ValueError("source run and pretraining split manifest differ")
    if run_config.get("seed") != 17:
        raise ValueError("source run seed differs from frozen value")

    source_scenes = {
        (int(row["layout_id"]), int(row["style_id"])) for row in source_split["episodes"]
    }
    source_records = [
        json.loads(line)
        for line in (source_samples_path / "records.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    source_train_instructions = [
        row["instruction"] for row in source_records if row.get("split") == "train"
    ]
    old_target_scenes = {
        tuple(map(int, key.replace("layout=", "").replace("style=", "").split(";")))
        for key in prior_target["target_metadata"]["episodes_per_scene"]
    }

    source_video_hashes: set[str] = set()
    source_video_count = 0
    for task, path in source_map.items():
        receipt = expected_source[task]
        if path.stat().st_size != receipt["bytes"] or _hash_file(path) != receipt["sha256"]:
            raise ValueError(f"source archive receipt mismatch for {task}")
        with tarfile.open(path, "r") as archive:
            members = {member.name: member for member in archive.getmembers() if member.isfile()}
            for name in sorted(members):
                if name.startswith(
                    f"lerobot/videos/chunk-000/observation.images.{VIDEO_KEY}/"
                ) and name.endswith(".mp4"):
                    stream = archive.extractfile(members[name])
                    if stream is None:
                        raise ValueError(f"unable to read source video member {name}")
                    source_video_hashes.add(_sha256_stream(stream))
                    source_video_count += 1

    target_scenes_by_task: dict[str, set[tuple[int, int]]] = {}
    target_video_hashes_by_task: dict[str, set[str]] = {}
    episodes_by_task: dict[str, list[dict[str, Any]]] = {}
    target_task_summaries: dict[str, dict[str, Any]] = {}
    sample_manifest_rows: list[dict[str, Any]] = []

    for task, path in target_archives:
        spec = expected_targets[task]
        if path.stat().st_size != int(spec["expected_bytes"]):
            raise ValueError(
                f"target archive size mismatch for {task}: {path.stat().st_size} "
                f"!= {spec['expected_bytes']}"
            )
        member_count = _validate_tar_paths(path)
        archive_sha1 = _hash_file(path, "sha1")
        archive_sha256 = _hash_file(path, "sha256")
        episodes, info = _load_episode_groups(path)
        episode_ids = [int(row["episode_index"]) for row in episodes]
        validate_episode_roster(episode_ids, task)
        if info.get("fps") != 20:
            raise ValueError(f"unexpected source frame rate for {task}: {info.get('fps')!r}")
        scenes = {
            (int(row["layout_id"]), int(row["style_id"])) for row in episodes
        }
        require_source_scene_disjoint(scenes, source_scenes, task)

        total_rows = 0
        episode_lengths: list[int] = []
        instruction_by_episode: list[str] = []
        video_hashes: set[str] = set()
        action_sum = np.zeros(12, dtype=np.float64)
        action_sum_squares = np.zeros(12, dtype=np.float64)
        action_min = np.full(12, np.inf, dtype=np.float64)
        action_max = np.full(12, -np.inf, dtype=np.float64)
        action_zero_count = np.zeros(12, dtype=np.int64)
        action_boundary_count = np.zeros(12, dtype=np.int64)
        with tarfile.open(path, "r") as archive:
            dataset_meta = _read_json_member(archive, "lerobot/extras/dataset_meta.json")
            task_rows = _read_jsonl_member(archive, "lerobot/meta/tasks.jsonl")
            episode_rows = _read_jsonl_member(archive, "lerobot/meta/episodes.jsonl")
            task_map = _load_task_map(archive)
            if dataset_meta.get("env") != task:
                raise ValueError(
                    f"dataset task metadata mismatch for {task}: {dataset_meta.get('env')!r}"
                )
            metadata_ids = [int(row["episode_index"]) for row in episode_rows]
            if sorted(metadata_ids) != sorted(episode_ids) or len(metadata_ids) != len(
                set(metadata_ids)
            ):
                raise ValueError(f"episode metadata and scene roster differ for {task}")
            task_indices = [int(row["task_index"]) for row in task_rows]
            if len(task_indices) != len(set(task_indices)):
                raise ValueError(f"duplicate task indices for {task}")

            metadata_by_id = {int(row["episode_index"]): row for row in episode_rows}
            for episode in sorted(episodes, key=lambda row: row["episode_index"]):
                episode_index = int(episode["episode_index"])
                meta = metadata_by_id[episode_index]
                task_descriptions = meta.get("tasks")
                if (
                    not isinstance(task_descriptions, list)
                    or len(task_descriptions) != 1
                    or not isinstance(task_descriptions[0], str)
                ):
                    raise ValueError(
                        f"missing single natural-language task for {task}/{episode_index}"
                    )
                rows = _episode_table(archive, task, episode_index)
                description_ids = rows.get("annotation.human.task_description")
                if description_ids is None or len(set(description_ids)) != 1:
                    raise ValueError(
                        f"missing or varying frame task instruction for {task}/{episode_index}"
                    )
                description_id = int(description_ids[0])
                if description_id not in task_map:
                    raise ValueError(
                        f"frame task instruction ID absent from task map for {task}/{episode_index}"
                    )
                frame_instruction = task_map[description_id]
                validate_instruction_alignment(
                    task_descriptions[0], frame_instruction, task, episode_index
                )
                if len(set(rows["task_index"])) != 1:
                    raise ValueError(f"task index changes within {task}/{episode_index}")
                if int(rows["task_index"][0]) not in task_map:
                    raise ValueError(
                        f"Parquet task index absent from task map for {task}/{episode_index}"
                    )
                states = np.asarray(rows["observation.state"], dtype=np.float32)
                actions = np.asarray(rows["action"], dtype=np.float32)
                if states.shape != (len(rows["episode_index"]), 16):
                    raise ValueError(f"unexpected state shape for {task}/{episode_index}")
                if actions.shape != (len(rows["episode_index"]), 12):
                    raise ValueError(f"unexpected action shape for {task}/{episode_index}")
                if not np.isfinite(states).all() or not np.isfinite(actions).all():
                    raise ValueError(f"non-finite state/action target for {task}/{episode_index}")
                validate_timestamps_20hz(
                    np.asarray(rows["timestamp"]), len(actions), task, episode_index
                )
                total_rows += len(actions)
                episode_lengths.append(len(actions))
                action_sum += actions.sum(axis=0, dtype=np.float64)
                action_sum_squares += np.square(actions, dtype=np.float64).sum(axis=0)
                action_min = np.minimum(action_min, actions.min(axis=0))
                action_max = np.maximum(action_max, actions.max(axis=0))
                action_zero_count += np.equal(actions, 0.0).sum(axis=0)
                action_boundary_count += (np.abs(actions) >= 0.999).sum(axis=0)
                instruction_by_episode.append(frame_instruction)
                video_name = _video_member_name(episode_index)
                video_member = archive.extractfile(video_name)
                if video_member is None:
                    raise ValueError(
                        f"missing required left-agentview video {task}/{episode_index}"
                    )
                video_hashes.add(_sha256_stream(video_member))
                sample_manifest_rows.append(
                    {
                        "task": task,
                        **episode,
                        "split": "target",
                    }
                )

        video_source_overlap = video_hashes & source_video_hashes
        if video_source_overlap:
            raise ValueError(f"exact target/source video stream overlap for {task}")
        target_scenes_by_task[task] = scenes
        target_video_hashes_by_task[task] = video_hashes
        episodes_by_task[task] = episodes
        action_mean = action_sum / total_rows
        action_variance = np.maximum(action_sum_squares / total_rows - action_mean**2, 0.0)
        target_task_summaries[task] = {
            "archive_name": path.name,
            "archive_bytes": path.stat().st_size,
            "archive_sha1": archive_sha1,
            "archive_sha256": archive_sha256,
            "tar_member_count": member_count,
            "episode_count": len(episodes),
            **publisher_count_diagnostic(len(episodes)),
            "frame_count": total_rows,
            "episode_frame_count_min": min(episode_lengths),
            "episode_frame_count_median": float(np.median(episode_lengths)),
            "episode_frame_count_max": max(episode_lengths),
            "fps": info["fps"],
            "video_streams": len(video_hashes),
            "scene_group_count": len(scenes),
            "scene_groups": [f"layout={x};style={y}" for x, y in sorted(scenes)],
            "source_scene_overlap_count": 0,
            "exact_video_stream_overlap_with_source_count": 0,
            "exact_instruction_coverage_vs_source_train": instruction_coverage(
                instruction_by_episode, source_train_instructions
            ),
            "target_archive_task_index_count": len(task_indices),
            "all_state_action_values_finite": True,
            "episode_and_frame_instruction_alignment": "exact for all episodes",
            "timestamps_match_contiguous_20_hz_frames": True,
            "action_target_profile_descriptive_only": {
                "per_dimension_mean": action_mean.tolist(),
                "per_dimension_std": np.sqrt(action_variance).tolist(),
                "per_dimension_min": action_min.tolist(),
                "per_dimension_max": action_max.tolist(),
                "per_dimension_exact_zero_fraction": (action_zero_count / total_rows).tolist(),
                "per_dimension_abs_ge_0_999_fraction": (
                    action_boundary_count / total_rows
                ).tolist(),
            },
            "all_required_video_members_present": True,
        }

    target_scene_overlap = {
        f"{left}_vs_{right}": len(target_scenes_by_task[left] & target_scenes_by_task[right])
        for index, left in enumerate(sorted(target_scenes_by_task))
        for right in sorted(target_scenes_by_task)[index + 1 :]
    }
    target_video_overlap = {
        f"{left}_vs_{right}": len(
            target_video_hashes_by_task[left] & target_video_hashes_by_task[right]
        )
        for index, left in enumerate(sorted(target_video_hashes_by_task))
        for right in sorted(target_video_hashes_by_task)[index + 1 :]
    }
    prior_target_overlap = {
        task: len(scenes & old_target_scenes) for task, scenes in target_scenes_by_task.items()
    }
    sample_manifest_rows.sort(key=lambda row: (row["task"], row["episode_index"]))
    split_payload = [
        [row["task"], row["episode_index"], row["scene_group"], row["split"]]
        for row in sample_manifest_rows
    ]
    split_hash = hashlib.sha256(
        json.dumps(split_payload, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    target_manifest = {
        "schema_version": 1,
        "source": "RoboCasa human target demonstrations; evaluation only",
        "source_repository_revision": protocol["source_revision"],
        "license": protocol["license"],
        "split_name": "target",
        "group_key": ["layout_id", "style_id"],
        "archive_receipts": [
            {
                "task": task,
                "archive_name": target_task_summaries[task]["archive_name"],
                "bytes": target_task_summaries[task]["archive_bytes"],
                "sha256": target_task_summaries[task]["archive_sha256"],
                "episodes": target_task_summaries[task]["episode_count"],
                "frames": target_task_summaries[task]["frame_count"],
                "videos": target_task_summaries[task]["video_streams"],
                "fps": target_task_summaries[task]["fps"],
            }
            for task in sorted(target_task_summaries)
        ],
        "split_hash": split_hash,
        "episodes": sample_manifest_rows,
    }
    output_dir.mkdir(parents=True)
    manifest_path = output_dir / "target-sample-manifest.json"
    manifest_path.write_text(
        json.dumps(target_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    result = {
        "schema_version": 1,
        "status": "metadata_and_exact_media_overlap_gates_passed_before_features",
        "protocol_sha256": _hash_file(protocol_path),
        "source_split_manifest_sha256": _hash_file(source_split_path),
        "source_samples_config_sha256": _hash_file(source_samples_path / "config.json"),
        "source_samples_records_sha256": _hash_file(source_samples_path / "records.jsonl"),
        "source_run_config_sha256": _hash_file(source_run_path / "config.json"),
        "source_scene_group_count": len(source_scenes),
        "source_video_stream_count": source_video_count,
        "source_unique_video_stream_sha256_count": len(source_video_hashes),
        "target_tasks": target_task_summaries,
        "target_task_scene_group_overlap_counts": target_scene_overlap,
        "target_task_exact_video_stream_overlap_counts": target_video_overlap,
        "scene_overlap_with_previously_open_target": prior_target_overlap,
        "target_sample_manifest_sha256": _hash_file(manifest_path),
        "source_target_scene_overlap_count": 0,
        "source_target_exact_video_stream_overlap_count": 0,
        "archive_sha1_is_publisher_authenticated": False,
        "features_or_predictions_generated": False,
        "target_rows_used_for_fit_or_normalization": False,
    }
    result_path = output_dir / "data-integrity-audit.json"
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    result["audit_result_sha256"] = _hash_file(result_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-archive", action="append", required=True, metavar="TASK=PATH")
    parser.add_argument("--source-archive", action="append", required=True, metavar="TASK=PATH")
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--source-split", type=Path, required=True)
    parser.add_argument("--source-samples", type=Path, required=True)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--prior-target-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit_target_task_transfer(
        [_parse_task_archive(item) for item in args.target_archive],
        [_parse_task_archive(item) for item in args.source_archive],
        protocol_path=args.protocol,
        source_split_path=args.source_split,
        source_samples_path=args.source_samples,
        source_run_path=args.source_run,
        prior_target_audit_path=args.prior_target_audit,
        output_dir=args.output,
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
