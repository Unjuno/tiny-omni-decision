"""Estimate TRAIN/validation Parquet and one-camera media bytes from pinned Hub metadata."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

DATASET_ID = "nvidia/PhysicalAI-Robotics-Manipulation-Kitchen-Demos"
REVISION = "522e4ffa3bb9d9729f79b241c65fc9e589f2659c"
CAMERA = "robot0_agentview_left"
MAX_TASK_TREE_BYTES = 5_000_000
_PARQUET_RE = re.compile(r"/data/chunk-\d+/episode_(\d+)\.parquet$")
_VIDEO_RE = re.compile(
    rf"/videos/chunk-\d+/observation[.]images[.]{re.escape(CAMERA)}/episode_(\d+)[.]mp4$"
)


def summarize_selected_file_sizes(
    *,
    items: list[dict[str, Any]],
    episode_groups: dict[int, str],
    train_groups: set[str],
    validation_groups: set[str],
) -> dict[str, Any]:
    """Count only exact episode Parquets and the Path A camera, by frozen group split."""
    if train_groups & validation_groups:
        raise ValueError("train and validation group IDs overlap")
    if not episode_groups or any(not group for group in episode_groups.values()):
        raise ValueError("episode-to-group mapping must be nonempty")

    sizes: dict[str, dict[int, int]] = {"parquet": {}, "video": {}}
    seen_paths: set[str] = set()
    for item in items:
        if item.get("type") != "file":
            continue
        path = item.get("path")
        size = item.get("size")
        if not isinstance(path, str) or not path.startswith("pretrain/"):
            raise ValueError("Hub tree contains a file outside PRETRAIN")
        if path in seen_paths:
            raise ValueError(f"duplicate Hub file path: {path}")
        seen_paths.add(path)
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise ValueError(f"invalid file size for {path}")
        match = _PARQUET_RE.search(path)
        kind = "parquet"
        if match is None:
            match = _VIDEO_RE.search(path)
            kind = "video"
        if match is None:
            continue
        episode = int(match.group(1))
        if episode not in episode_groups:
            raise ValueError(f"asset references an episode without identity metadata: {path}")
        if episode in sizes[kind]:
            raise ValueError(f"multiple {kind} assets found for episode {episode}")
        sizes[kind][episode] = size

    selected_episodes = {
        split: {
            episode
            for episode, group in episode_groups.items()
            if group in (train_groups if split == "train" else validation_groups)
        }
        for split in ("train", "validation")
    }
    expected = selected_episodes["train"] | selected_episodes["validation"]
    for kind in sizes:
        missing = expected - sizes[kind].keys()
        if missing:
            raise ValueError(f"missing {kind} assets for selected episodes: {sorted(missing)}")

    counts = {split: len(episodes) for split, episodes in selected_episodes.items()}
    counts["excluded_prior_or_reserved"] = len(episode_groups) - len(expected)
    byte_counts = {
        kind: {
            split: sum(sizes[kind][episode] for episode in episodes)
            for split, episodes in selected_episodes.items()
        }
        for kind in sizes
    }
    for kind in byte_counts:
        byte_counts[kind]["combined"] = sum(byte_counts[kind].values())
    byte_counts["combined"] = {
        split: byte_counts["parquet"][split] + byte_counts["video"][split]
        for split in ("train", "validation", "combined")
    }
    return {
        "selected_episode_counts": counts,
        "selected_asset_counts": {
            "parquet": sum(counts[split] for split in ("train", "validation")),
            "video": sum(counts[split] for split in ("train", "validation")),
        },
        "camera": CAMERA,
        "bytes": byte_counts,
        "all_camera_and_other_files_downloaded": False,
    }


def _request_tree(lerobot_root: str) -> tuple[list[dict[str, Any]], bytes]:
    encoded = urllib.parse.quote(lerobot_root, safe="/")
    url = (
        f"https://huggingface.co/api/datasets/{DATASET_ID}/tree/{REVISION}/"
        f"{encoded}?recursive=true&expand=false"
    )
    request = urllib.request.Request(
        url, headers={"User-Agent": "tiny-omni-selected-data-footprint/1"}
    )
    with urllib.request.urlopen(request, timeout=45) as response:
        raw = response.read(MAX_TASK_TREE_BYTES + 1)
    if len(raw) > MAX_TASK_TREE_BYTES:
        raise ValueError(f"task file tree exceeds {MAX_TASK_TREE_BYTES} byte cap: {lerobot_root}")
    items = json.loads(raw)
    if not isinstance(items, list):
        raise ValueError("Hub task tree response must be a list")
    return items, raw


def _read_group_rows(
    paths: list[Path],
) -> dict[tuple[str, str], tuple[str, dict[int, str]]]:
    tasks: dict[tuple[str, str], tuple[str, dict[int, str]]] = {}
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line:
                continue
            row = json.loads(line)
            source_parts = row.get("source_path", "").split("/")
            task = row.get("task")
            episode = row.get("episode_index")
            group = row.get("group_id")
            if len(source_parts) < 5 or source_parts[0] != "pretrain":
                raise ValueError("group row has invalid PRETRAIN source path")
            partition = source_parts[1]
            version = source_parts[3]
            if (
                not isinstance(task, str)
                or not isinstance(episode, int)
                or not isinstance(group, str)
            ):
                raise ValueError("group row lacks task, episode, or group identity")
            key = (partition, task)
            if key not in tasks:
                tasks[key] = (version, {})
            elif tasks[key][0] != version:
                raise ValueError(f"multiple pinned versions for {partition}/{task}")
            per_task = tasks[key][1]
            if episode in per_task:
                raise ValueError(f"duplicate episode identity in {partition}/{task}: {episode}")
            per_task[episode] = group
    return tasks


def screen_footprint(
    *,
    split_path: Path,
    group_rows_paths: list[Path],
    workers: int = 4,
) -> dict[str, Any]:
    if workers < 1 or workers > 8:
        raise ValueError("workers must be between 1 and 8")
    raw_split = split_path.read_bytes()
    split = json.loads(raw_split)
    if split.get("source_revision") != REVISION:
        raise ValueError("group split uses an unexpected dataset revision")
    train_groups = set(split["train_groups"])
    validation_groups = set(split["validation_groups"])
    if train_groups & validation_groups:
        raise ValueError("group split has cross-split leakage")

    tasks = _read_group_rows(group_rows_paths)
    jobs: list[tuple[str, tuple[str, str], dict[int, str]]] = []
    for key, (version, episode_groups) in sorted(tasks.items()):
        partition, task = key
        jobs.append((f"pretrain/{partition}/{task}/{version}/lerobot", key, episode_groups))

    future_map = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for root, key, episode_groups in jobs:
            future = pool.submit(_request_tree, root)
            future_map[future] = (root, key, episode_groups)
        task_results = []
        for future in as_completed(future_map):
            root, key, episode_groups = future_map[future]
            items, raw = future.result()
            if any(not item.get("path", "").startswith(root + "/") for item in items):
                raise ValueError(f"task file tree escaped its pinned PRETRAIN directory: {root}")
            selected_groups = (train_groups | validation_groups) & set(episode_groups.values())
            if selected_groups:
                result = summarize_selected_file_sizes(
                    items=items,
                    episode_groups=episode_groups,
                    train_groups=train_groups,
                    validation_groups=validation_groups,
                )
            else:
                result = {
                    "selected_episode_counts": {
                        "train": 0,
                        "validation": 0,
                        "excluded_prior_or_reserved": len(episode_groups),
                    },
                    "selected_asset_counts": {"parquet": 0, "video": 0},
                    "camera": CAMERA,
                    "bytes": {
                        "parquet": {"train": 0, "validation": 0, "combined": 0},
                        "video": {"train": 0, "validation": 0, "combined": 0},
                        "combined": {"train": 0, "validation": 0, "combined": 0},
                    },
                    "all_camera_and_other_files_downloaded": False,
                }
            task_results.append(
                {
                    "partition": key[0],
                    "task": key[1],
                    **result,
                    "tree_response_bytes": len(raw),
                    "tree_response_sha256": hashlib.sha256(raw).hexdigest(),
                }
            )

    all_train = sum(x["selected_episode_counts"]["train"] for x in task_results)
    all_validation = sum(x["selected_episode_counts"]["validation"] for x in task_results)
    all_excluded = sum(
        x["selected_episode_counts"]["excluded_prior_or_reserved"] for x in task_results
    )
    totals = {
        kind: {
            split_name: sum(x["bytes"][kind][split_name] for x in task_results)
            for split_name in ("train", "validation", "combined")
        }
        for kind in ("parquet", "video", "combined")
    }
    return {
        "schema_version": 1,
        "status": "PASS_PINNED_METADATA_FOOTPRINT_ONLY_NO_MEDIA_DOWNLOADED",
        "source": {
            "dataset_id": DATASET_ID,
            "revision": REVISION,
            "partition_scope": "PRETRAIN only",
        },
        "inputs": {
            "split_path": str(split_path),
            "split_sha256": hashlib.sha256(raw_split).hexdigest(),
            "group_rows_paths": [str(path) for path in group_rows_paths],
            "group_rows_sha256": [
                hashlib.sha256(path.read_bytes()).hexdigest() for path in group_rows_paths
            ],
            "seed": split["seed"],
        },
        "scope": {
            "tasks": len(task_results),
            "train_selected_episodes": all_train,
            "validation_selected_episodes": all_validation,
            "excluded_prior_or_reserved_episodes": all_excluded,
            "camera": CAMERA,
            "pixels_or_media_downloaded": False,
            "labels_or_parquet_contents_read": False,
            "model_loaded_or_evaluated": False,
            "gpu_used": False,
        },
        "bytes": totals,
        "tasks": sorted(task_results, key=lambda item: (item["partition"], item["task"])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--group-rows", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    result = screen_footprint(
        split_path=args.split,
        group_rows_paths=args.group_rows,
        workers=args.workers,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(
        json.dumps(
            {"status": result["status"], "scope": result["scope"], "bytes": result["bytes"]}
        )
    )


if __name__ == "__main__":
    main()
