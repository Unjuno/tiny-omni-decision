"""Audit typed RoboCasa action labels on the frozen selected-task TRAIN split."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path
from typing import Any

import numpy as np

from scripts.pretrained_reuse.audit_robocasa365_pretrain_groups import (
    REPO_ID,
    REVISION,
    sha256_bytes,
)

MAX_PARQUET_BYTES = 2_000_000
MAX_TOTAL_BYTES = 500_000_000
USER_AGENT = "tiny-omni-decision-multitask-train-action-audit/1"


def select_frozen_train_rows(
    group_rows: list[dict[str, Any]],
    train_groups: set[str],
    validation_groups: set[str],
    *,
    expected_candidate_groups: int,
    expected_fresh_groups: int,
) -> list[dict[str, Any]]:
    if train_groups & validation_groups:
        raise ValueError("frozen train and validation group IDs overlap")
    all_groups = {row.get("group_id") for row in group_rows}
    if None in all_groups or len(all_groups) != expected_candidate_groups:
        raise ValueError("candidate group set differs from frozen inventory")
    if len(all_groups - train_groups - validation_groups) != (
        expected_candidate_groups - expected_fresh_groups
    ):
        raise ValueError("unassigned candidate groups differ from prior/reserved exclusions")
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, int]] = set()
    for row in group_rows:
        path = row.get("source_path", "")
        task = row.get("task")
        episode_index = row.get("episode_index")
        if not path.startswith("pretrain/") or "/lerobot/extras/episode_" not in path:
            raise ValueError("only frozen PRETRAIN episode metadata paths are allowed")
        if not isinstance(task, str) or not isinstance(episode_index, int) or episode_index < 0:
            raise ValueError("invalid task or episode identity row")
        path_parts = path.split("/")
        if (
            len(path_parts) < 7
            or path_parts[2] != task
            or path_parts[1]
            not in {
                "atomic",
                "composite",
            }
        ):
            raise ValueError("task metadata path does not match its PRETRAIN task identity")
        key = (path_parts[1], task, episode_index)
        if key in seen:
            raise ValueError("duplicate task/episode row")
        seen.add(key)
        if row["group_id"] in train_groups:
            rows.append(row)
        # Validation label payloads and all unassigned prior/reserved episodes
        # are never added to the download list.
    if not rows:
        raise ValueError("no selected TRAIN episodes")
    return sorted(rows, key=lambda row: (row["task"], row["episode_index"]))


def parquet_source_path(row: dict[str, Any]) -> str:
    episode_index = row["episode_index"]
    version = row["source_path"].split("/lerobot/extras/")[0]
    if not version.startswith("pretrain/"):
        raise ValueError("episode source path escaped PRETRAIN")
    return (
        # The pinned RoboCasa LeRobot exports place 1,000 episode files per
        # chunk. DryDishes episodes 100+ are still in chunk-000; using a
        # 100-file assumption silently constructs nonexistent chunk-001 URLs.
        f"{version}/lerobot/data/chunk-{episode_index // 1000:03d}/"
        f"episode_{episode_index:06d}.parquet"
    )


def _download(path: str, *, retries: int = 2) -> bytes:
    url = (
        f"https://huggingface.co/datasets/{REPO_ID}/resolve/{REVISION}/"
        f"{urllib.parse.quote(path, safe='/')}?download=true"
    )
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                if response.status != 200:
                    raise ValueError(f"unexpected HTTP status {response.status}")
                raw = response.read(MAX_PARQUET_BYTES + 1)
            if len(raw) > MAX_PARQUET_BYTES:
                raise ValueError(f"episode Parquet exceeds byte cap: {path}")
            return raw
        except urllib.error.HTTPError as error:
            if error.code in {401, 403, 404} or attempt == retries:
                raise RuntimeError(
                    f"pinned TRAIN Parquet request failed for {path}: HTTP {error.code}"
                ) from error
        except (TimeoutError, urllib.error.URLError) as error:
            if attempt == retries:
                raise RuntimeError(f"pinned TRAIN Parquet request failed: {path}") from error
        time.sleep(0.5 * (attempt + 1))
    raise RuntimeError("unreachable retry state")


def inspect_train_parquet(raw: bytes, *, episode_index: int) -> dict[str, Any]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.read_table(pa.BufferReader(raw))
    required = {"action", "episode_index", "timestamp", "frame_index", "task_index"}
    if required - set(table.column_names):
        raise ValueError(
            f"Parquet lacks required fields: {sorted(required - set(table.column_names))}"
        )
    actions = np.asarray(table.column("action").to_pylist(), dtype=np.float64)
    if actions.ndim != 2 or actions.shape[1] != 12 or actions.shape[0] == 0:
        raise ValueError("expected non-empty 12D action matrix")
    episode_ids = set(table.column("episode_index").to_pylist())
    if episode_ids != {episode_index}:
        raise ValueError("Parquet episode_index differs from TRAIN identity row")
    timestamps = table.column("timestamp").to_numpy(zero_copy_only=False)
    frame_indices = table.column("frame_index").to_numpy(zero_copy_only=False)
    task_indices = set(table.column("task_index").to_pylist())
    gripper = actions[:, 11]
    valid_gripper_pairs = np.isfinite(gripper[:-1]) & np.isfinite(gripper[1:])
    transitions = np.count_nonzero(
        np.sign(gripper[1:][valid_gripper_pairs]) != np.sign(gripper[:-1][valid_gripper_pairs])
    )
    return {
        "frames": int(table.num_rows),
        "finite_action_values": int(np.isfinite(actions).sum()),
        "action_value_count": int(actions.size),
        "base_motion_active_frames": int(np.count_nonzero(np.abs(actions[:, :4]) > 1e-8)),
        "control_mode_values": Counter(
            str(value) for value in np.rint(actions[np.isfinite(actions[:, 4]), 4]).astype(int)
        ),
        "gripper_values": Counter(
            str(value) for value in np.round(gripper[np.isfinite(gripper)], 5)
        ),
        "gripper_negative_frames": int(np.count_nonzero(gripper < 0)),
        "gripper_zero_frames": int(np.count_nonzero(gripper == 0)),
        "gripper_positive_frames": int(np.count_nonzero(gripper > 0)),
        "gripper_within_episode_transitions": int(transitions),
        "timestamps_strictly_increasing": bool(np.all(np.diff(timestamps) > 0)),
        "frame_indices_strictly_increasing": bool(np.all(np.diff(frame_indices) > 0)),
        "task_indices": sorted(int(value) for value in task_indices),
    }


def run_audit(
    *,
    group_result_path: Path,
    group_rows_paths: list[Path],
    action_schema_result_path: Path,
    output_dir: Path,
    reuse_parquet_root: Path | None = None,
    workers: int = 8,
) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing attempt: {output_dir}")
    if workers < 1 or workers > 12:
        raise ValueError("workers must be between 1 and 12")
    group_result = json.loads(group_result_path.read_text(encoding="utf-8"))
    if group_result.get("source", {}).get("revision") != REVISION:
        raise ValueError("combined group result revision mismatch")
    action_schemas = json.loads(action_schema_result_path.read_text(encoding="utf-8"))
    if action_schemas.get("source", {}).get("revision") != REVISION:
        raise ValueError("action schema audit revision mismatch")
    if action_schemas.get("distinct_action_component_maps") != 1:
        raise ValueError("action component map is not common across selected tasks")
    expected_task_keys = {
        (item["partition"], item["task"]) for item in group_result["selection"]["tasks"]
    }
    schema_task_keys = {(item["partition"], item["task"]) for item in action_schemas["tasks"]}
    if schema_task_keys != expected_task_keys or len(expected_task_keys) != 40:
        raise ValueError("action schema inventory differs from the frozen 40-task sample")
    rows = [
        json.loads(line)
        for path in group_rows_paths
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    row_task_keys = {(row["source_path"].split("/")[1], row["task"]) for row in rows}
    if row_task_keys != expected_task_keys:
        raise ValueError("group rows differ from frozen task selection")
    split = group_result["split"]
    selected = select_frozen_train_rows(
        rows,
        set(split["train_groups"]),
        set(split["validation_groups"]),
        expected_candidate_groups=split["candidate_unique_groups"],
        expected_fresh_groups=split["fresh_unique_groups"],
    )
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing attempt: {output_dir}")
    output_dir.mkdir(parents=True)
    data_root = output_dir / "train-parquet"
    data_root.mkdir()
    jobs = [(row, parquet_source_path(row)) for row in selected]
    per_task: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "episodes": 0,
            "group_ids": set(),
            "frames": 0,
            "finite_action_values": 0,
            "action_value_count": 0,
            "base_motion_active_frames": 0,
            "control_mode_values": Counter(),
            "gripper_values": Counter(),
            "gripper_negative_frames": 0,
            "gripper_zero_frames": 0,
            "gripper_positive_frames": 0,
            "gripper_within_episode_transitions": 0,
            "episodes_with_both_gripper_signs": 0,
            "timestamp_monotonic_episodes": 0,
            "frame_index_monotonic_episodes": 0,
            "task_indices": set(),
        }
    )
    combined = {
        key: 0
        for key in (
            "episodes",
            "frames",
            "finite_action_values",
            "action_value_count",
            "base_motion_active_frames",
            "gripper_negative_frames",
            "gripper_zero_frames",
            "gripper_positive_frames",
            "gripper_within_episode_transitions",
            "episodes_with_both_gripper_signs",
            "timestamp_monotonic_episodes",
            "frame_index_monotonic_episodes",
        )
    }
    combined["control_mode_values"] = Counter()
    combined["gripper_values"] = Counter()
    combined["group_ids"] = set()
    receipts: list[dict[str, Any]] = []
    total_bytes = 0
    cached_jobs: list[tuple[dict[str, Any], str, bytes]] = []
    remote_jobs: list[tuple[dict[str, Any], str]] = []
    for row, source_path in jobs:
        cached_path = (
            reuse_parquet_root
            / row["source_path"].split("/")[1]
            / row["task"]
            / f"episode_{row['episode_index']:06d}.parquet"
            if reuse_parquet_root is not None
            else None
        )
        if cached_path is not None and cached_path.is_file():
            raw = cached_path.read_bytes()
            if len(raw) > MAX_PARQUET_BYTES:
                raise ValueError(f"cached TRAIN Parquet exceeds byte cap: {cached_path}")
            cached_jobs.append((row, source_path, raw))
        else:
            remote_jobs.append((row, source_path))

    completed_jobs = iter(cached_jobs)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        future_to_job = {
            pool.submit(_download, path): (row, path) for row, path in remote_jobs
        }

        def remote_results():
            for future in concurrent.futures.as_completed(future_to_job):
                row, source_path = future_to_job[future]
                yield row, source_path, future.result()

        for completed, (row, source_path, raw) in enumerate(
            chain(completed_jobs, remote_results()), start=1
        ):
            total_bytes += len(raw)
            if total_bytes > MAX_TOTAL_BYTES:
                raise ValueError("aggregate TRAIN Parquet download exceeds byte budget")
            destination = (
                data_root
                / row["source_path"].split("/")[1]
                / row["task"]
                / f"episode_{row['episode_index']:06d}.parquet"
            )
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(raw)
            summary = inspect_train_parquet(raw, episode_index=row["episode_index"])
            task_key = f"{row['source_path'].split('/')[1]}/{row['task']}"
            task_summary = per_task[task_key]
            task_summary["episodes"] += 1
            combined["episodes"] += 1
            task_summary["group_ids"].add(row["group_id"])
            task_summary["task_indices"].update(summary["task_indices"])
            for key in (
                "frames",
                "finite_action_values",
                "action_value_count",
                "base_motion_active_frames",
                "gripper_negative_frames",
                "gripper_zero_frames",
                "gripper_positive_frames",
                "gripper_within_episode_transitions",
            ):
                task_summary[key] += summary[key]
                combined[key] += summary[key]
            task_summary["control_mode_values"].update(summary["control_mode_values"])
            task_summary["gripper_values"].update(summary["gripper_values"])
            combined["control_mode_values"].update(summary["control_mode_values"])
            combined["gripper_values"].update(summary["gripper_values"])
            if summary["gripper_negative_frames"] and summary["gripper_positive_frames"]:
                task_summary["episodes_with_both_gripper_signs"] += 1
                combined["episodes_with_both_gripper_signs"] += 1
            if summary["timestamps_strictly_increasing"]:
                task_summary["timestamp_monotonic_episodes"] += 1
                combined["timestamp_monotonic_episodes"] += 1
            if summary["frame_indices_strictly_increasing"]:
                task_summary["frame_index_monotonic_episodes"] += 1
                combined["frame_index_monotonic_episodes"] += 1
            task_summary["group_ids"].add(row["group_id"])
            combined["group_ids"].add(row["group_id"])
            receipts.append(
                {
                    "partition": row["source_path"].split("/")[1],
                    "task": row["task"],
                    "episode_index": row["episode_index"],
                    "group_id": row["group_id"],
                    "parquet_source_path": source_path,
                    "parquet_bytes": len(raw),
                    "parquet_sha256": sha256_bytes(raw),
                    **summary,
                }
            )
            if completed % 100 == 0:
                print(f"audited {completed}/{len(jobs)} frozen TRAIN episodes", flush=True)
    for value in per_task.values():
        value["group_ids"] = len(value["group_ids"])
        value["control_mode_values"] = dict(sorted(value["control_mode_values"].items()))
        value["gripper_values"] = dict(sorted(value["gripper_values"].items()))
        value["task_indices"] = sorted(value["task_indices"])
    combined["group_ids"] = len(combined["group_ids"])
    combined["control_mode_values"] = dict(sorted(combined["control_mode_values"].items()))
    combined["gripper_values"] = dict(sorted(combined["gripper_values"].items()))
    result = {
        "status": "TRAIN_ONLY_MULTITASK_ACTION_SUPPORT_AUDIT_NOT_MODEL_QUALITY",
        "source": {"repo_id": REPO_ID, "revision": REVISION},
        "input_hashes": {
            "combined_group_result": sha256_bytes(group_result_path.read_bytes()),
            "action_schema_result": sha256_bytes(action_schema_result_path.read_bytes()),
            "group_rows": [sha256_bytes(path.read_bytes()) for path in group_rows_paths],
        },
        "frozen_split": {
            "train_groups": len(split["train_groups"]),
            "validation_groups": len(split["validation_groups"]),
            "validation_labels_or_parquet_read": False,
            "prior_or_reserved_episode_labels_read": False,
        },
        "scope": {
            "train_episodes": len(receipts),
            "train_groups_observed": combined["group_ids"],
            "train_tasks": len(per_task),
            "train_parquet_bytes": total_bytes,
            "video_or_image_payloads_read": False,
            "validation_payloads_read": False,
            "model_fit_or_evaluation": False,
            "gpu_used": False,
        },
        "pooled_train_action_support": combined,
        "per_task_train_action_support": dict(sorted(per_task.items())),
        "episode_receipts": sorted(
            receipts, key=lambda r: (r["partition"], r["task"], r["episode_index"])
        ),
        "training_parquet_dir": str(data_root),
    }
    (output_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group-result", type=Path, required=True)
    parser.add_argument("--group-rows", type=Path, nargs=2, required=True)
    parser.add_argument("--action-schema-result", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reuse-parquet-root", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    result = run_audit(
        group_result_path=args.group_result,
        group_rows_paths=args.group_rows,
        action_schema_result_path=args.action_schema_result,
        output_dir=args.output_dir,
        reuse_parquet_root=args.reuse_parquet_root,
        workers=args.workers,
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "train_episodes": result["scope"]["train_episodes"],
                "train_groups": result["scope"]["train_groups_observed"],
                "train_frames": result["pooled_train_action_support"]["frames"],
                "gripper_values": result["pooled_train_action_support"]["gripper_values"],
                "validation_payloads_read": result["scope"]["validation_payloads_read"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
