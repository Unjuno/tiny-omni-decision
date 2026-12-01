"""Verify the pinned RoboCasa target-human archive without extracting it."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
import unicodedata
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from scripts.pretrained_reuse.freeze_robocasa_scene_split import _load_episode_groups

EXPECTED_BYTES = 561_387_520
EXPECTED_SHA1 = "6e6afc84af5880360476c55af9fdeb0955a20f40"
EXPECTED_TASK = "PickPlaceCounterToCabinet"
EXPECTED_SCENES = 10


def _hash_file(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_tar_paths(archive_path: Path) -> int:
    seen: set[str] = set()
    with tarfile.open(archive_path, "r") as archive:
        members = archive.getmembers()
        for member in members:
            path = PurePosixPath(member.name)
            windows_path = PureWindowsPath(member.name)
            if (
                path.is_absolute()
                or windows_path.is_absolute()
                or windows_path.drive
                or ".." in path.parts
                or "\\" in member.name
            ):
                raise ValueError(f"unsafe tar path: {member.name}")
            if member.name in seen:
                raise ValueError(f"duplicate tar member: {member.name}")
            seen.add(member.name)
            if not (member.isfile() or member.isdir()):
                raise ValueError(f"unsupported tar entry type: {member.name}")
    return len(members)


def validate_rosters(
    target_episodes: list[dict[str, Any]],
    pretraining_episodes: list[dict[str, Any]],
    *,
    expected_scene_count: int = EXPECTED_SCENES,
) -> dict[str, Any]:
    if not target_episodes:
        raise ValueError("target archive contains no episode metadata")
    target_ids = [int(row["episode_index"]) for row in target_episodes]
    if len(target_ids) != len(set(target_ids)):
        raise ValueError("target archive has duplicate episode indices")
    if sorted(target_ids) != list(range(len(target_ids))):
        raise ValueError("target episode IDs are not contiguous from zero")
    target_groups = {
        (int(row["layout_id"]), int(row["style_id"])) for row in target_episodes
    }
    pretraining_groups = {
        (int(row["layout_id"]), int(row["style_id"])) for row in pretraining_episodes
    }
    overlap = target_groups & pretraining_groups
    if overlap:
        raise ValueError(f"target/pretraining scene-group overlap: {sorted(overlap)}")
    if len(target_groups) != expected_scene_count:
        raise ValueError(
            f"target scene-group count {len(target_groups)} != expected {expected_scene_count}"
        )
    return {
        "episode_count": len(target_episodes),
        "publisher_described_episode_count": 500,
        "publisher_count_deviation": len(target_episodes) - 500,
        "scene_group_count": len(target_groups),
        "pretraining_scene_group_count": len(pretraining_groups),
        "scene_overlap_count": 0,
        "episodes_per_scene": {
            f"layout={layout};style={style}": sum(
                (int(row["layout_id"]), int(row["style_id"])) == (layout, style)
                for row in target_episodes
            )
            for layout, style in sorted(target_groups)
        },
    }


def instruction_coverage(
    target_instructions: list[str], pretraining_train_instructions: list[str]
) -> dict[str, int]:
    if not target_instructions or not pretraining_train_instructions:
        raise ValueError("instruction coverage requires target and source-train strings")
    def normalize(value: str) -> str:
        return " ".join(unicodedata.normalize("NFKC", value).casefold().split())

    target_exact = set(target_instructions)
    train_exact = set(pretraining_train_instructions)
    target_normalized = {normalize(value) for value in target_instructions}
    train_normalized = {normalize(value) for value in pretraining_train_instructions}
    return {
        "target_episode_instruction_count": len(target_instructions),
        "target_unique_instruction_count": len(target_exact),
        "source_train_unique_instruction_count": len(train_exact),
        "exact_shared_unique_instruction_count": len(target_exact & train_exact),
        "normalized_shared_unique_instruction_count": len(
            target_normalized & train_normalized
        ),
    }


def audit_target_archive(
    archive_path: Path,
    pretraining_manifest_path: Path,
    pretraining_samples_path: Path,
    protocol_manifest_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    if output_path.exists():
        raise FileExistsError(output_path)
    if archive_path.stat().st_size != EXPECTED_BYTES:
        raise ValueError(
            f"archive bytes {archive_path.stat().st_size} != expected {EXPECTED_BYTES}"
        )
    sha1 = _hash_file(archive_path, "sha1")
    if sha1 != EXPECTED_SHA1:
        raise ValueError(f"publisher SHA-1 mismatch: {sha1}")
    sha256 = _hash_file(archive_path, "sha256")
    member_count = _validate_tar_paths(archive_path)
    target_episodes, info = _load_episode_groups(archive_path)
    pretraining_manifest = json.loads(pretraining_manifest_path.read_text(encoding="utf-8"))
    with tarfile.open(archive_path, "r") as archive:
        episode_stream = archive.extractfile("lerobot/meta/episodes.jsonl")
        task_stream = archive.extractfile("lerobot/meta/tasks.jsonl")
        dataset_meta_stream = archive.extractfile("lerobot/extras/dataset_meta.json")
        if episode_stream is None or task_stream is None or dataset_meta_stream is None:
            raise ValueError("target archive is missing LeRobot task/episode metadata")
        episode_metadata = [
            json.loads(line)
            for line in episode_stream.read().decode("utf-8").splitlines()
            if line.strip()
        ]
        task_metadata = [
            json.loads(line)
            for line in task_stream.read().decode("utf-8").splitlines()
            if line.strip()
        ]
        dataset_meta = json.load(dataset_meta_stream)
    if dataset_meta.get("env") != EXPECTED_TASK:
        raise ValueError(f"target archive task mismatch: {dataset_meta.get('env')!r}")
    episode_ids = [int(row["episode_index"]) for row in episode_metadata]
    if len(episode_ids) != len(set(episode_ids)) or set(episode_ids) != {
        int(row["episode_index"]) for row in target_episodes
    }:
        raise ValueError("episodes.jsonl and per-episode scene metadata disagree")
    target_instructions = []
    for row in episode_metadata:
        tasks = row.get("tasks")
        if not isinstance(tasks, list) or len(tasks) != 1 or not isinstance(tasks[0], str):
            raise ValueError("each target episode must have exactly one natural-language task")
        target_instructions.append(tasks[0])
    if len({int(row["task_index"]) for row in task_metadata}) != len(task_metadata):
        raise ValueError("target task metadata has duplicate task IDs")
    source_records_path = pretraining_samples_path / "records.jsonl"
    source_records = [
        json.loads(line)
        for line in source_records_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    source_train_instructions = [
        row["instruction"]
        for row in source_records
        if row.get("split") == "train" and row.get("task") == EXPECTED_TASK
    ]
    instruction_stats = instruction_coverage(target_instructions, source_train_instructions)
    target_task = {
        "task": EXPECTED_TASK,
        "episodes": target_episodes,
    }
    if not any(item.get("task") == EXPECTED_TASK for item in pretraining_manifest["episodes"]):
        raise ValueError("pretraining manifest does not contain the matched task")
    roster = validate_rosters(target_task["episodes"], pretraining_manifest["episodes"])
    if info.get("fps") != 20:
        raise ValueError(f"unexpected target fps: {info.get('fps')!r}")

    result = json.loads(protocol_manifest_path.read_text(encoding="utf-8"))
    result["status"] = "metadata_verified_before_features"
    result["archive_gate_status"] = "pass"
    result["publisher_count_deviation"] = roster["publisher_count_deviation"]
    result["scene_overlap_gate_status"] = "pass"
    result["computed_archive_sha1"] = sha1
    result["computed_archive_sha256"] = sha256
    result["archive_path"] = str(archive_path)
    result["archive_bytes"] = archive_path.stat().st_size
    result["tar_member_count"] = member_count
    result["target_metadata"] = {
        **roster,
        **instruction_stats,
        "task": dataset_meta["env"],
        "human_demo_source": "teleoperation per pinned RoboCasa dataset release",
        "target_task_string_count": len(task_metadata),
        "fps": info.get("fps"),
        "frames": info.get("total_frames"),
        "videos": info.get("total_videos"),
        "episode_roster_sha256": hashlib.sha256(
            json.dumps(
                [
                    [row["episode_index"], row["scene_group"]]
                    for row in sorted(target_episodes, key=lambda item: item["episode_index"])
                ],
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest(),
    }
    result["pretraining_scene_manifest_sha256"] = _hash_file(
        pretraining_manifest_path, "sha256"
    )
    result["source_train_records_sha256"] = _hash_file(source_records_path, "sha256")
    result["target_predictions_generated"] = False
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--pretraining-manifest", type=Path, required=True)
    parser.add_argument("--pretraining-samples", type=Path, required=True)
    parser.add_argument("--protocol-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit_target_archive(
        args.archive,
        args.pretraining_manifest,
        args.pretraining_samples,
        args.protocol_manifest,
        args.output,
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "archive_sha256": result["computed_archive_sha256"],
                "target_metadata": result["target_metadata"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
