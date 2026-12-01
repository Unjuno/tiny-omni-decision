"""Freeze a scene-grouped split for a small RoboCasa human-demo study."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import Any

SOURCE_REVISION = "e1e5355827e76b937255d252d053017e9a225bbd"
DEFAULT_VALIDATION_FRACTION = 0.2


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def scene_group_order(groups: set[tuple[int, int]], seed: int) -> list[tuple[int, int]]:
    """Return a stable pseudorandom ordering independent of archive order."""
    return sorted(
        groups,
        key=lambda group: (
            hashlib.sha256(f"{seed}|{group[0]}|{group[1]}".encode("ascii")).hexdigest(),
            group,
        ),
    )


def assign_scene_splits(
    groups: set[tuple[int, int]],
    *,
    seed: int,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
) -> dict[tuple[int, int], str]:
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be strictly between 0 and 1")
    if len(groups) < 2:
        raise ValueError("at least two unique scene groups are required")
    ordered = scene_group_order(groups, seed)
    validation_count = min(len(groups) - 1, max(1, round(len(groups) * validation_fraction)))
    validation_groups = set(ordered[:validation_count])
    return {group: "validation" if group in validation_groups else "train" for group in groups}


def _load_episode_groups(archive_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    episodes: list[dict[str, Any]] = []
    with tarfile.open(archive_path, "r") as archive:
        members = {member.name: member for member in archive.getmembers() if member.isfile()}
        info_member = members.get("lerobot/meta/info.json")
        if info_member is None:
            raise ValueError(f"missing lerobot/meta/info.json in {archive_path.name}")
        info_file = archive.extractfile(info_member)
        if info_file is None:
            raise ValueError(f"unable to read metadata in {archive_path.name}")
        info = json.load(info_file)

        episode_names = sorted(
            name
            for name in members
            if name.startswith("lerobot/extras/episode_") and name.endswith("/ep_meta.json")
        )
        if not episode_names:
            raise ValueError(f"no episode metadata found in {archive_path.name}")
        for name in episode_names:
            parts = name.split("/")
            try:
                episode_index = int(parts[-2].removeprefix("episode_"))
            except (IndexError, ValueError) as exc:
                raise ValueError(f"invalid episode metadata path: {name}") from exc
            metadata_file = archive.extractfile(members[name])
            if metadata_file is None:
                raise ValueError(f"unable to read episode metadata: {name}")
            metadata = json.load(metadata_file)
            layout_id = metadata.get("layout_id")
            style_id = metadata.get("style_id")
            if not isinstance(layout_id, int) or not isinstance(style_id, int):
                raise ValueError(f"missing integer layout/style identity: {name}")
            parquet_name = f"lerobot/data/chunk-000/episode_{episode_index:06d}.parquet"
            if parquet_name not in members:
                raise ValueError(f"missing episode table: {parquet_name}")
            episodes.append(
                {
                    "episode_index": episode_index,
                    "layout_id": layout_id,
                    "style_id": style_id,
                    "scene_group": f"layout={layout_id};style={style_id}",
                    "parquet_path": parquet_name,
                }
            )
    return episodes, info


def build_manifest(
    archives: list[tuple[str, Path]],
    *,
    seed: int = 17,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
) -> dict[str, Any]:
    if len({task for task, _ in archives}) != len(archives):
        raise ValueError("task names must be unique")
    rows: list[dict[str, Any]] = []
    archive_receipts: list[dict[str, Any]] = []
    for task, path in archives:
        if not path.is_file():
            raise FileNotFoundError(path)
        episodes, info = _load_episode_groups(path)
        if len({row["episode_index"] for row in episodes}) != len(episodes):
            raise ValueError(f"duplicate episode indices in {path.name}")
        file_hash = sha256_file(path)
        archive_receipts.append(
            {
                "task": task,
                "archive_name": path.name,
                "bytes": path.stat().st_size,
                "sha256": file_hash,
                "episodes": len(episodes),
                "frames": info.get("total_frames"),
                "videos": info.get("total_videos"),
                "fps": info.get("fps"),
            }
        )
        for episode in episodes:
            rows.append({"task": task, **episode})

    groups = {(row["layout_id"], row["style_id"]) for row in rows}
    splits = assign_scene_splits(groups, seed=seed, validation_fraction=validation_fraction)
    for row in rows:
        row["split"] = splits[(row["layout_id"], row["style_id"])]

    train_groups = {(row["layout_id"], row["style_id"]) for row in rows if row["split"] == "train"}
    validation_groups = {
        (row["layout_id"], row["style_id"]) for row in rows if row["split"] == "validation"
    }
    if train_groups & validation_groups:
        raise AssertionError("scene group leaked across train/validation")

    by_task: dict[str, dict[str, Any]] = {}
    for task, _ in archives:
        task_rows = [row for row in rows if row["task"] == task]
        by_task[task] = {
            "episodes": len(task_rows),
            "train_episodes": sum(row["split"] == "train" for row in task_rows),
            "validation_episodes": sum(row["split"] == "validation" for row in task_rows),
            "unique_scene_groups": len({(row["layout_id"], row["style_id"]) for row in task_rows}),
        }

    shared_groups: dict[tuple[int, int], set[str]] = defaultdict(set)
    for row in rows:
        shared_groups[(row["layout_id"], row["style_id"])].add(row["task"])

    return {
        "schema_version": 1,
        "source": "RoboCasa human pretraining demos",
        "source_repository_revision": SOURCE_REVISION,
        "license": "CC-BY-4.0 (pinned upstream README; attribution required)",
        "seed": seed,
        "validation_fraction": validation_fraction,
        "group_key": ["layout_id", "style_id"],
        "split_hash": hashlib.sha256(
            json.dumps(
                [
                    [row["task"], row["episode_index"], row["scene_group"], row["split"]]
                    for row in sorted(rows, key=lambda item: (item["task"], item["episode_index"]))
                ],
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest(),
        "archive_receipts": archive_receipts,
        "unique_scene_groups": len(groups),
        "train_scene_groups": len(train_groups),
        "validation_scene_groups": len(validation_groups),
        "scene_groups_shared_across_tasks": sum(
            len(task_names) > 1 for task_names in shared_groups.values()
        ),
        "per_task": by_task,
        "episodes": sorted(rows, key=lambda item: (item["task"], item["episode_index"])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        action="append",
        required=True,
        metavar="TASK=PATH",
        help="repeat once per pinned train archive",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    args = parser.parse_args()
    archives = []
    for item in args.archive:
        task, separator, raw_path = item.partition("=")
        if not separator or not task or not raw_path:
            parser.error("--archive values must have the form TASK=PATH")
        archives.append((task, Path(raw_path)))
    manifest = build_manifest(
        archives,
        seed=args.seed,
        validation_fraction=args.validation_fraction,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "split_hash": manifest["split_hash"],
                "episodes": len(manifest["episodes"]),
                "train_scene_groups": manifest["train_scene_groups"],
                "validation_scene_groups": manifest["validation_scene_groups"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
