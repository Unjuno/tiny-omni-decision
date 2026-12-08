"""Audit pinned RoboCasa video-file metadata for TRAIN/validation integrity."""

from __future__ import annotations

import argparse
import json
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

from scripts.pretrained_reuse.audit_robocasa365_pretrain_groups import (
    REPO_ID,
    REVISION,
    sha256_bytes,
)

MAX_INFO_BYTES = 1_000_000


def select_split_rows(
    rows: list[dict[str, Any]], train_groups: set[str], validation_groups: set[str]
) -> dict[str, list[dict[str, Any]]]:
    if train_groups & validation_groups:
        raise ValueError("train and validation group IDs overlap")
    result: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
    seen: set[tuple[str, str, int]] = set()
    for row in rows:
        source = row.get("source_path", "")
        task = row.get("task")
        episode_index = row.get("episode_index")
        group_id = row.get("group_id")
        if not source.startswith("pretrain/") or "/lerobot/extras/episode_" not in source:
            raise ValueError("only PRETRAIN episode identity rows are allowed")
        pieces = source.split("/")
        if (
            len(pieces) < 8
            or pieces[2] != task
            or pieces[1] not in {"atomic", "composite"}
            or not isinstance(episode_index, int)
            or episode_index < 0
            or not isinstance(group_id, str)
        ):
            raise ValueError("invalid PRETRAIN task/episode/group identity")
        key = (pieces[1], task, episode_index)
        if key in seen:
            raise ValueError("duplicate task/episode identity")
        seen.add(key)
        split = "train" if group_id in train_groups else (
            "validation" if group_id in validation_groups else None
        )
        if split:
            result[split].append(row)
    for split_rows in result.values():
        split_rows.sort(key=lambda row: (row["source_path"], row["episode_index"]))
    if not result["train"] or not result["validation"]:
        raise ValueError("frozen split has no selected TRAIN or validation rows")
    return result


def version_prefix(row: dict[str, Any]) -> str:
    prefix = row["source_path"].split("/lerobot/extras/")[0]
    if not prefix.startswith("pretrain/"):
        raise ValueError("episode identity escaped PRETRAIN")
    return prefix


def expected_video_paths(
    row: dict[str, Any], video_features: list[str]
) -> list[tuple[str, str]]:
    version = version_prefix(row)
    episode_index = row["episode_index"]
    chunk = episode_index // 1000
    stem = f"episode_{episode_index:06d}.mp4"
    return [
        (
            f"{version}/lerobot/videos/chunk-{chunk:03d}/{feature}/{stem}",
            feature,
        )
        for feature in sorted(video_features)
    ]


def _download_info(path: str) -> bytes:
    url = (
        f"https://huggingface.co/datasets/{REPO_ID}/resolve/{REVISION}/"
        f"{urllib.parse.quote(path, safe='/')}?download=true"
    )
    request = urllib.request.Request(
        url, headers={"User-Agent": "tiny-omni-video-identity-audit/1"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        raw = response.read(MAX_INFO_BYTES + 1)
    if len(raw) > MAX_INFO_BYTES:
        raise ValueError(f"pinned task info.json exceeds metadata size limit: {path}")
    return raw


def summarize_video_receipts(receipts: list[dict[str, Any]]) -> dict[str, Any]:
    hashes_by_split: dict[str, set[str]] = {"train": set(), "validation": set()}
    hash_identities: dict[str, set[tuple[str, str, str, int]]] = defaultdict(set)
    hash_splits: dict[str, set[str]] = defaultdict(set)
    for item in receipts:
        digest = item.get("lfs_sha256")
        if digest:
            hashes_by_split[item["split"]].add(digest)
            hash_splits[digest].add(item["split"])
            hash_identities[digest].add(
                (item["partition"], item["task"], item["feature"], item["episode_index"])
            )
    overlap = hashes_by_split["train"] & hashes_by_split["validation"]
    duplicate_hashes = {
        digest: sorted([list(identity) for identity in identities])
        for digest, identities in hash_identities.items()
        if len(identities) > 1
    }
    return {
        "train_unique_video_sha256": len(hashes_by_split["train"]),
        "validation_unique_video_sha256": len(hashes_by_split["validation"]),
        "cross_split_video_sha256_overlap_count": len(overlap),
        "cross_split_video_sha256_overlap": sorted(overlap),
        "reused_sha256_across_distinct_episode_stream_identities": duplicate_hashes,
    }


def run_audit(
    *,
    group_result_path: Path,
    group_rows_paths: list[Path],
    action_schema_result_path: Path,
    output_dir: Path,
    api: Any | None = None,
) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing attempt: {output_dir}")
    group_result = json.loads(group_result_path.read_text(encoding="utf-8"))
    if group_result.get("source", {}).get("revision") != REVISION:
        raise ValueError("group inventory revision mismatch")
    schema_result = json.loads(action_schema_result_path.read_text(encoding="utf-8"))
    if schema_result.get("source", {}).get("revision") != REVISION:
        raise ValueError("video schema revision mismatch")
    expected_tasks = {
        (task["partition"], task["task"]) for task in group_result["selection"]["tasks"]
    }
    if len(expected_tasks) != 40:
        raise ValueError("frozen inventory must contain exactly 40 selected tasks")
    schema_tasks = {
        (task["partition"], task["task"]) for task in schema_result["tasks"]
    }
    if schema_tasks != expected_tasks:
        raise ValueError("video schema audit differs from frozen task selection")
    rows = [
        json.loads(line)
        for path in group_rows_paths
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    row_tasks = {(row["source_path"].split("/")[1], row["task"]) for row in rows}
    if row_tasks != expected_tasks:
        raise ValueError("group rows differ from frozen task selection")
    split = group_result["split"]
    selected = select_split_rows(
        rows, set(split["train_groups"]), set(split["validation_groups"])
    )
    task_rows = {"train": selected["train"], "validation": selected["validation"]}

    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    output_dir.mkdir(parents=True)
    result_root = output_dir / "task-info"
    result_root.mkdir()
    per_task: dict[str, dict[str, Any]] = {}
    info_receipts: list[dict[str, Any]] = []
    video_receipts: list[dict[str, Any]] = []
    missing_expected: list[dict[str, Any]] = []
    missing_hash: list[dict[str, Any]] = []
    task_versions = sorted({version_prefix(row) for rs in task_rows.values() for row in rs})
    for version in task_versions:
        partition, task = version.split("/")[1:3]
        key = f"{partition}/{task}"
        info_path = f"{version}/lerobot/meta/info.json"
        info_raw = _download_info(info_path)
        info = json.loads(info_raw)
        video_features = sorted(
            name
            for name, feature in info.get("features", {}).items()
            if feature.get("dtype") == "video"
        )
        if not video_features:
            raise ValueError(f"no video feature declared in pinned task info: {key}")
        local_info_path = result_root / partition / task / "info.json"
        local_info_path.parent.mkdir(parents=True, exist_ok=True)
        local_info_path.write_bytes(info_raw)
        info_receipts.append(
            {
                "partition": partition,
                "task": task,
                "path": info_path,
                "bytes": len(info_raw),
                "sha256": sha256_bytes(info_raw),
                "fps": info.get("fps"),
                "video_features": video_features,
                "total_episodes": info.get("total_episodes"),
            }
        )
        tree = list(
            api.list_repo_tree(
                REPO_ID,
                repo_type="dataset",
                revision=REVISION,
                path_in_repo=f"{version}/lerobot/videos",
                recursive=True,
            )
        )
        by_path = {item.path: item for item in tree if item.path.endswith(".mp4")}
        task_summary: dict[str, Any] = {
            "video_features": video_features,
            "train_episodes": len([r for r in task_rows["train"] if version_prefix(r) == version]),
            "validation_episodes": len(
                [r for r in task_rows["validation"] if version_prefix(r) == version]
            ),
            "train_video_files": 0,
            "validation_video_files": 0,
            "missing_expected_video_files": 0,
            "missing_lfs_hash_or_size": 0,
            "estimated_train_video_bytes": 0,
            "estimated_validation_video_bytes": 0,
        }
        for split_name in ("train", "validation"):
            for row in task_rows[split_name]:
                if version_prefix(row) != version:
                    continue
                for expected_path, feature in expected_video_paths(row, video_features):
                    item = by_path.get(expected_path)
                    identity = {
                        "split": split_name,
                        "partition": partition,
                        "task": task,
                        "episode_index": row["episode_index"],
                        "group_id": row["group_id"],
                        "feature": feature,
                        "path": expected_path,
                    }
                    if item is None:
                        missing_expected.append(identity)
                        task_summary["missing_expected_video_files"] += 1
                        continue
                    size = getattr(item, "size", None)
                    lfs = getattr(item, "lfs", None)
                    digest = getattr(lfs, "sha256", None) if lfs else None
                    if size is None or digest is None:
                        missing_hash.append(identity)
                        task_summary["missing_lfs_hash_or_size"] += 1
                    else:
                        task_summary[f"{split_name}_video_files"] += 1
                        task_summary[f"estimated_{split_name}_video_bytes"] += int(size)
                    video_receipts.append(
                        {
                            **identity,
                            "size_bytes": size,
                            "lfs_sha256": digest,
                            "blob_id": getattr(item, "blob_id", None),
                        }
                    )
        per_task[key] = task_summary

    identity_summary = summarize_video_receipts(video_receipts)
    result = {
        "status": "PINNED_VIDEO_METADATA_SPLIT_IDENTITY_AUDIT_NO_MEDIA_READ",
        "source": {"repo_id": REPO_ID, "revision": REVISION},
        "input_hashes": {
            "combined_group_result": sha256_bytes(group_result_path.read_bytes()),
            "action_schema_result": sha256_bytes(action_schema_result_path.read_bytes()),
            "group_rows": [sha256_bytes(path.read_bytes()) for path in group_rows_paths],
        },
        "frozen_split": {
            "train_groups": len(split["train_groups"]),
            "validation_groups": len(split["validation_groups"]),
            "train_episodes": len(task_rows["train"]),
            "validation_episodes": len(task_rows["validation"]),
            "train_validation_group_overlap": 0,
            "validation_labels_or_parquet_read": False,
        },
        "scope": {
            "selected_tasks": len(per_task),
            "task_info_files_read": len(info_receipts),
            "video_metadata_entries_expected": len(video_receipts) + len(missing_expected),
            "video_metadata_entries_found": len(video_receipts),
            "missing_expected_video_files": missing_expected,
            "missing_lfs_hash_or_size": missing_hash,
            "video_or_image_payloads_read": False,
            "model_or_gpu_used": False,
            "training_performed": False,
        },
        "video_identity": identity_summary,
        "estimated_payload_bytes": {
            split_name: sum(
                int(task[f"estimated_{split_name}_video_bytes"]) for task in per_task.values()
            )
            for split_name in ("train", "validation")
        },
        "per_task": dict(sorted(per_task.items())),
        "task_info_receipts": sorted(info_receipts, key=lambda x: (x["partition"], x["task"])),
        "video_file_receipts": sorted(
            video_receipts,
            key=lambda x: (x["split"], x["partition"], x["task"], x["episode_index"], x["feature"]),
        ),
    }
    (output_dir / "result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group-result", type=Path, required=True)
    parser.add_argument("--group-rows", type=Path, nargs=2, required=True)
    parser.add_argument("--action-schema-result", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = run_audit(
        group_result_path=args.group_result,
        group_rows_paths=args.group_rows,
        action_schema_result_path=args.action_schema_result,
        output_dir=args.output_dir,
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "train_episodes": result["frozen_split"]["train_episodes"],
                "validation_episodes": result["frozen_split"]["validation_episodes"],
                "video_files": result["scope"]["video_metadata_entries_found"],
                "missing": len(result["scope"]["missing_expected_video_files"]),
                "cross_split_hash_overlap": result["video_identity"][
                    "cross_split_video_sha256_overlap_count"
                ],
                "media_read": result["scope"]["video_or_image_payloads_read"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
