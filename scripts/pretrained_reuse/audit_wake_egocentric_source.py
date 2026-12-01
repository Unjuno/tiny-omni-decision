"""Audit pinned Wake egocentric exports using metadata only; never opens media."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_checksums(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})\s+(.+)", line.strip())
        if not match:
            raise ValueError("malformed SHA256SUMS row")
        digest, name = match.groups()
        name = name.replace("\\", "/")
        if name in result:
            raise ValueError("duplicate SHA256SUMS path")
        result[name] = digest
    return result


def _video_path(row: dict[str, Any]) -> str:
    chunk = int(row["videos/observation.images.ego/chunk_index"])
    index = int(row["videos/observation.images.ego/file_index"])
    return f"videos/observation.images.ego/chunk-{chunk:03d}/file-{index:03d}.mp4"


def _array_count(value: Any) -> int:
    if value is None:
        return 0
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return int(float(value[0])) if value else 0
    return int(float(value))


def _media_overlap(
    full_video_hashes: set[str],
    sample_video_hashes: set[str],
    full_group_by_hash: dict[str, str],
    sample_group_by_hash: dict[str, str],
) -> dict[str, Any]:
    shared_hashes = full_video_hashes & sample_video_hashes
    return {
        "sample_unique_video_hashes": len(sample_video_hashes),
        "exact_hashes_found_in_full_release": len(shared_hashes),
        "sample_hash_overlap_fraction": len(shared_hashes) / len(sample_video_hashes)
        if sample_video_hashes
        else 0.0,
        "sample_groups_mapped_by_exact_media_hash_to_full_release": len(
            {full_group_by_hash[value] for value in shared_hashes}
        ),
        "sample_groups_by_sample_local_contributor_id": len(set(sample_group_by_hash.values())),
    }


def _release_summary(root: Path) -> dict[str, Any]:
    import pyarrow.parquet as parquet

    info_path = root / "meta" / "info.json"
    stats_path = root / "meta" / "stats.json"
    episode_path = root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    checksums_path = root / "SHA256SUMS"
    api_path = root / "revision-files-api.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    rows = parquet.read_table(episode_path).to_pylist()
    checksums = read_checksums(checksums_path)
    api = json.loads(api_path.read_text(encoding="utf-8"))
    file_sizes = {
        row["rfilename"]: int(row["size"])
        for row in api["siblings"]
        if row.get("size") is not None
    }
    if len(rows) != int(info["total_episodes"]):
        raise ValueError("episode metadata row count does not match pinned info.json")

    contributor_ids = [str(row["contributor_id"]) for row in rows]
    if any(not value or value == "None" for value in contributor_ids):
        raise ValueError("missing contributor group identity")
    episode_indices = [int(row["episode_index"]) for row in rows]
    if len(episode_indices) != len(set(episode_indices)):
        raise ValueError("duplicate episode_index")

    video_paths = [_video_path(row) for row in rows]
    missing = [name for name in video_paths if name not in checksums or name not in file_sizes]
    if missing:
        raise ValueError("a metadata video path has no pinned hash/size entry")
    video_hashes = [checksums[name] for name in video_paths]
    if len(video_hashes) != len(set(video_hashes)):
        raise ValueError("duplicate video content hash within release")

    contributor_counts = Counter(contributor_ids)
    task_to_groups: dict[str, set[str]] = defaultdict(set)
    task_counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()
    imu_frames = 0
    hand_frames = 0
    imu_episodes = 0
    hand_episodes = 0
    for row, contributor_id in zip(rows, contributor_ids, strict=True):
        task = str(row["task_id"])
        task_to_groups[task].add(contributor_id)
        task_counts[task] += 1
        category_counts[str(row["task_category"])] += 1
        imu_count = _array_count(row.get("observation.imu.accel/count"))
        hand_count = _array_count(row.get("observation.state/count"))
        imu_frames += imu_count
        hand_frames += hand_count
        imu_episodes += imu_count > 0
        hand_episodes += hand_count > 0

    one_shortest_per_group = {}
    for row, video_path, contributor_id in zip(rows, video_paths, contributor_ids, strict=True):
        current = one_shortest_per_group.get(contributor_id)
        if current is None or float(row["duration_s"]) < current[0]:
            one_shortest_per_group[contributor_id] = (
                float(row["duration_s"]),
                int(file_sizes[video_path]),
            )
    sorted_sizes = sorted(size for _, size in one_shortest_per_group.values())
    return {
        "release_episode_count": len(rows),
        "unique_contributor_groups": len(set(contributor_ids)),
        "contributors_with_multiple_episodes": sum(
            value > 1 for value in contributor_counts.values()
        ),
        "total_episode_hours": round(sum(float(row["duration_s"]) for row in rows) / 3600, 4),
        "unique_tasks": len(task_to_groups),
        "tasks_with_at_least_5_episodes": sum(value >= 5 for value in task_counts.values()),
        "max_contributor_groups_per_task": max(map(len, task_to_groups.values())),
        "episode_category_counts": dict(sorted(category_counts.items())),
        "video_files": len(video_paths),
        "video_bytes_total": sum(file_sizes[name] for name in video_paths),
        "video_bytes_min": min(file_sizes[name] for name in video_paths),
        "video_bytes_max": max(file_sizes[name] for name in video_paths),
        "one_shortest_episode_per_contributor": {
            "groups": len(one_shortest_per_group),
            "duration_hours": round(
                sum(value[0] for value in one_shortest_per_group.values()) / 3600, 4
            ),
            "video_bytes_total": sum(value[1] for value in one_shortest_per_group.values()),
            "smallest_groups_video_bytes_with_cap_200": sum(
                sorted_sizes[: min(200, len(sorted_sizes))]
            ),
            "groups_in_smallest_group_subset": min(200, len(sorted_sizes)),
        },
        "imu": {
            "frames_with_samples": imu_frames,
            "episodes_with_samples": imu_episodes,
            "frames_total": int(info["total_frames"]),
            "card_stats": stats.get("observation.imu.accel", {}),
        },
        "estimated_hand_pose": {
            "frames_with_samples": hand_frames,
            "episodes_with_samples": hand_episodes,
            "frames_total": int(info["total_frames"]),
            "card_stats": stats.get("observation.state", {}),
        },
        "episode_metadata_sha256": sha256(episode_path),
        "info_json_sha256": sha256(info_path),
        "stats_json_sha256": sha256(stats_path),
        "readme_sha256": sha256(root / "README.md"),
        "checksums_file_sha256": sha256(checksums_path),
        "revision_file_list_sha256": sha256(api_path),
        "video_content_hashes": sorted(video_hashes),
        "contributor_groups_by_video_hash": dict(zip(video_hashes, contributor_ids, strict=True)),
    }


def summarize(full_root: Path, sample_root: Path) -> dict[str, Any]:
    full = _release_summary(full_root)
    sample = _release_summary(sample_root)
    full_hashes = set(full.pop("video_content_hashes"))
    full_group_by_hash = full.pop("contributor_groups_by_video_hash")
    sample_hashes = set(sample.pop("video_content_hashes"))
    sample_group_by_hash = sample.pop("contributor_groups_by_video_hash")
    return {
        "source": "Wake Egocentric 100h and Wake Egocentric 10h sample",
        "full_release": full,
        "sample_release": sample,
        "cross_release_media_overlap": _media_overlap(
            full_hashes, sample_hashes, full_group_by_hash, sample_group_by_hash
        ),
        "split_and_task_gates": {
            "official_validation_or_test_split_present": False,
            "all_source_rows_are_train_only": True,
            "sample_group_count_below_provisional_200": sample["unique_contributor_groups"] < 200,
            "per_task_1000_example_gate_met": False,
            "release_overlap_requires_content_hash_dedup": True,
        },
        "media_was_opened_or_downloaded": False,
        "raw_text_or_identifiers_emitted": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-root", type=Path, required=True)
    parser.add_argument("--sample-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = summarize(args.full_root, args.sample_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
