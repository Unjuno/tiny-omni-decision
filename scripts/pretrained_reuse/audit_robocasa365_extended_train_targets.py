"""Audit action and outcome targets on the fixed RoboCasa 60-task TRAIN groups."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scripts.pretrained_reuse.audit_robocasa365_multitask_outcome_support import (
    summarize_episode,
)
from scripts.pretrained_reuse.audit_robocasa365_pretrain_groups import (
    REPO_ID,
    REVISION,
    sha256_bytes,
)
from scripts.pretrained_reuse.audit_robocasa_multitask_train_action_support import (
    inspect_train_parquet,
    parquet_source_path,
    select_frozen_train_rows,
)

MAX_PARQUET_BYTES = 2_000_000
MAX_TOTAL_BYTES = 500_000_000
USER_AGENT = "tiny-omni-robocasa60-train-target-audit/1"
EXTENSION_RESULT_SHA256 = "856cf60d707ad682357361b1d31a96aa0c7d3f725918154a99a0260840d03d90"
EXTENSION_ROWS_SHA256 = "80e7662876e2160251159b5a7badba53c61d274f50ac4feeb667543536d8883e"
COMBINED_SPLIT_SHA256 = "54b6ee45ccb4376cf88d68a4a42125b31c62b08aecaa6e739dead300e92c198e"


def _read_inputs(
    group_result_path: Path, group_rows_path: Path, combined_split_path: Path
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    if sha256_bytes(group_result_path.read_bytes()) != EXTENSION_RESULT_SHA256:
        raise ValueError("added-task group result differs from the frozen receipt")
    if sha256_bytes(group_rows_path.read_bytes()) != EXTENSION_ROWS_SHA256:
        raise ValueError("added-task group rows differ from the frozen receipt")
    if sha256_bytes(combined_split_path.read_bytes()) != COMBINED_SPLIT_SHA256:
        raise ValueError("60-task combined split differs from the frozen receipt")
    result = json.loads(group_result_path.read_text(encoding="utf-8"))
    split = json.loads(combined_split_path.read_text(encoding="utf-8"))
    if result.get("source", {}).get("revision") != REVISION:
        raise ValueError("added-task group result source revision mismatch")
    if result.get("scope", {}).get("labels_or_parquet_read") is not False:
        raise ValueError("added-task identity audit is not label-blind")
    rows = [
        json.loads(line)
        for line in group_rows_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    if not isinstance(split.get("train_groups"), list) or not isinstance(
        split.get("validation_groups"), list
    ):
        raise ValueError("combined split lacks fixed train/validation groups")
    if set(split["train_groups"]) & set(split["validation_groups"]):
        raise ValueError("combined TRAIN and validation groups overlap")
    return result, rows, split


def select_extended_train_rows(
    group_result: dict[str, Any], rows: list[dict[str, Any]], split: dict[str, Any]
) -> list[dict[str, Any]]:
    candidate_groups = group_result.get("split", {}).get("candidate_unique_groups")
    fresh_groups = group_result.get("split", {}).get("fresh_unique_groups")
    if candidate_groups != 1384 or fresh_groups != 721:
        raise ValueError("added-task candidate/fresh group counts differ from the receipt")
    tasks = {row.get("task") for row in rows}
    if len(tasks) != 20 or None in tasks:
        raise ValueError("expected the frozen 20 added PRETRAIN tasks")
    return select_frozen_train_rows(
        rows,
        set(split["train_groups"]),
        set(split["validation_groups"]),
        expected_candidate_groups=candidate_groups,
        expected_fresh_groups=fresh_groups,
    )


def list_source_files(selected_rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, set[str]] = defaultdict(set)
    for row in selected_rows:
        path = parquet_source_path(row)
        grouped["/".join(path.split("/")[:-1])].add(path)

    files: dict[str, dict[str, Any]] = {}
    for folder, wanted in sorted(grouped.items()):
        url = (
            f"https://huggingface.co/api/datasets/{REPO_ID}/tree/{REVISION}/"
            f"{urllib.parse.quote(folder, safe='/')}"
        )
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=30) as response:
            if response.status != 200:
                raise ValueError(f"unexpected source listing status {response.status}")
            listing = json.loads(response.read())
        by_path = {item.get("path"): item for item in listing}
        for path in wanted:
            item = by_path.get(path)
            if item is None or item.get("type") != "file":
                raise ValueError(f"pinned TRAIN Parquet missing from source listing: {path}")
            lfs = item.get("lfs") or {}
            digest = lfs.get("oid")
            size = item.get("size")
            if not isinstance(size, int) or size < 1 or size > MAX_PARQUET_BYTES:
                raise ValueError(f"pinned TRAIN Parquet exceeds per-file cap: {path}")
            if not isinstance(digest, str) or len(digest) != 64:
                raise ValueError(f"pinned TRAIN Parquet lacks a SHA-256: {path}")
            files[path] = {"bytes": size, "sha256": digest}

    if set(files) != {parquet_source_path(row) for row in selected_rows}:
        raise ValueError("source file listing does not exactly cover the selected TRAIN set")
    total_bytes = sum(file["bytes"] for file in files.values())
    if total_bytes > MAX_TOTAL_BYTES:
        raise ValueError("pinned TRAIN Parquets exceed the aggregate download cap")
    return {
        "source_revision": REVISION,
        "limits": {
            "per_file_bytes": MAX_PARQUET_BYTES,
            "aggregate_bytes": MAX_TOTAL_BYTES,
        },
        "files": dict(sorted(files.items())),
        "file_count": len(files),
        "aggregate_bytes": total_bytes,
    }


def validate_source_file_manifest(
    manifest: dict[str, Any], selected_rows: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    if manifest.get("source_revision") != REVISION:
        raise ValueError("source file manifest revision mismatch")
    files = manifest.get("files")
    expected_paths = {parquet_source_path(row) for row in selected_rows}
    if not isinstance(files, dict) or set(files) != expected_paths:
        raise ValueError("source file manifest does not exactly cover frozen TRAIN rows")
    for path, record in files.items():
        if (
            not isinstance(record, dict)
            or not isinstance(record.get("bytes"), int)
            or record["bytes"] < 1
            or record["bytes"] > MAX_PARQUET_BYTES
            or not isinstance(record.get("sha256"), str)
            or len(record["sha256"]) != 64
        ):
            raise ValueError(f"invalid pinned file receipt: {path}")
    if sum(record["bytes"] for record in files.values()) > MAX_TOTAL_BYTES:
        raise ValueError("pinned source file manifest exceeds the aggregate byte cap")
    return files


def _download_pinned(path: str, expected: dict[str, Any]) -> bytes:
    url = (
        f"https://huggingface.co/datasets/{REPO_ID}/resolve/{REVISION}/"
        f"{urllib.parse.quote(path, safe='/')}?download=true"
    )
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                if response.status != 200:
                    raise ValueError(f"unexpected download status {response.status}: {path}")
                raw = response.read(MAX_PARQUET_BYTES + 1)
            if len(raw) != expected["bytes"]:
                raise ValueError(f"downloaded Parquet byte count mismatch: {path}")
            if sha256_bytes(raw) != expected["sha256"]:
                raise ValueError(f"downloaded Parquet SHA-256 mismatch: {path}")
            return raw
        except urllib.error.HTTPError as error:
            if error.code in {401, 403, 404} or attempt == 2:
                raise RuntimeError(
                    f"pinned TRAIN Parquet failed: HTTP {error.code}: {path}"
                ) from error
        except (TimeoutError, urllib.error.URLError):
            if attempt == 2:
                raise RuntimeError(f"pinned TRAIN Parquet download failed: {path}") from None
        time.sleep(0.5 * (attempt + 1))
    raise RuntimeError("unreachable retry state")


def audit_targets(
    *,
    group_result_path: Path,
    group_rows_path: Path,
    combined_split_path: Path,
    source_files_path: Path,
    output_dir: Path,
    workers: int = 4,
) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite an existing attempt: {output_dir}")
    if not 1 <= workers <= 8:
        raise ValueError("workers must be between 1 and 8")
    group_result, rows, split = _read_inputs(
        group_result_path, group_rows_path, combined_split_path
    )
    selected = select_extended_train_rows(group_result, rows, split)
    source_manifest_bytes = source_files_path.read_bytes()
    source_manifest = json.loads(source_manifest_bytes)
    expected_files = validate_source_file_manifest(source_manifest, selected)

    import pyarrow as pa
    import pyarrow.parquet as pq

    output_dir.mkdir(parents=True)
    parquet_root = output_dir / "train-parquet"
    receipts: list[dict[str, Any]] = []
    per_task: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "episodes": 0,
            "group_ids": set(),
            "frames": 0,
            "action_value_count": 0,
            "finite_action_values": 0,
            "base_motion_active_frames": 0,
            "gripper_negative_frames": 0,
            "gripper_zero_frames": 0,
            "gripper_positive_frames": 0,
            "gripper_within_episode_transitions": 0,
            "episodes_with_both_gripper_signs": 0,
            "reward_positive_frames": 0,
            "reward_negative_frames": 0,
            "reward_nonzero_frames": 0,
            "reward_sum": 0.0,
            "done_true_frames": 0,
            "done_true_only_at_final_frame_episodes": 0,
            "reward_value_counts": Counter(),
            "task_indices": set(),
        }
    )
    total_bytes = 0
    job_items = [
        (row, parquet_source_path(row), expected_files[parquet_source_path(row)])
        for row in selected
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        future_to_job = {
            pool.submit(_download_pinned, path, expected): (row, path, expected)
            for row, path, expected in job_items
        }
        for completed, future in enumerate(concurrent.futures.as_completed(future_to_job), start=1):
            row, source_path, expected = future_to_job[future]
            raw = future.result()
            total_bytes += len(raw)
            if total_bytes > MAX_TOTAL_BYTES:
                raise ValueError("actual TRAIN download exceeded the aggregate byte cap")
            table = pq.read_table(pa.BufferReader(raw))
            required_outcome = {"next.reward", "next.done"}
            if required_outcome - set(table.column_names):
                raise ValueError(f"missing outcome targets in pinned TRAIN Parquet: {source_path}")
            action_summary = inspect_train_parquet(raw, episode_index=row["episode_index"])
            outcome = summarize_episode(
                table.column("next.reward").combine_chunks().to_pylist(),
                table.column("next.done").combine_chunks().to_pylist(),
            )
            if outcome["frames"] != action_summary["frames"]:
                raise ValueError(f"action and outcome lengths differ: {source_path}")

            partition = row["source_path"].split("/")[1]
            task_key = f"{partition}/{row['task']}"
            target = per_task[task_key]
            target["episodes"] += 1
            target["group_ids"].add(row["group_id"])
            for key in (
                "frames",
                "action_value_count",
                "finite_action_values",
                "base_motion_active_frames",
                "gripper_negative_frames",
                "gripper_zero_frames",
                "gripper_positive_frames",
                "gripper_within_episode_transitions",
            ):
                source_key = "frames" if key == "frames" else key
                target[key] += action_summary[source_key]
            target["task_indices"].update(action_summary["task_indices"])
            target.setdefault("gripper_values", Counter())
            target.setdefault("control_mode_values", Counter())
            target["gripper_values"].update(action_summary["gripper_values"])
            target["control_mode_values"].update(action_summary["control_mode_values"])
            if (
                action_summary["gripper_negative_frames"]
                and action_summary["gripper_positive_frames"]
            ):
                target["episodes_with_both_gripper_signs"] += 1
            for key in (
                "reward_positive_frames",
                "reward_negative_frames",
                "reward_nonzero_frames",
                "reward_sum",
                "done_true_frames",
            ):
                target[key] += outcome[key]
            target["reward_value_counts"].update(outcome["reward_value_counts"])
            if outcome["done_true_only_at_final_frame"]:
                target["done_true_only_at_final_frame_episodes"] += 1

            parquet_path = (
                parquet_root
                / partition
                / row["task"]
                / f"episode_{row['episode_index']:06d}.parquet"
            )
            parquet_path.parent.mkdir(parents=True, exist_ok=True)
            parquet_path.write_bytes(raw)
            receipts.append(
                {
                    "partition": partition,
                    "task": row["task"],
                    "episode_index": row["episode_index"],
                    "group_id": row["group_id"],
                    "source_path": source_path,
                    "bytes": len(raw),
                    "publisher_sha256": expected["sha256"],
                    "downloaded_sha256": sha256_bytes(raw),
                    "action": action_summary,
                    "outcome": outcome,
                }
            )
            if completed % 100 == 0:
                print(f"audited {completed}/{len(selected)} added-task TRAIN Parquets", flush=True)

    for target in per_task.values():
        target["group_ids"] = len(target["group_ids"])
        target["task_indices"] = sorted(target["task_indices"])
        for key in ("gripper_values", "control_mode_values", "reward_value_counts"):
            target[key] = dict(sorted(target[key].items()))

    result = {
        "status": "TRAIN_ONLY_EXTENDED_ACTION_OUTCOME_SUPPORT_NOT_MODEL_QUALITY",
        "source": {"repo_id": REPO_ID, "revision": REVISION, "license": "CC BY 4.0"},
        "inputs": {
            "group_result_sha256": sha256_bytes(group_result_path.read_bytes()),
            "group_rows_sha256": sha256_bytes(group_rows_path.read_bytes()),
            "combined_split_sha256": sha256_bytes(combined_split_path.read_bytes()),
            "source_file_manifest_sha256": sha256_bytes(source_manifest_bytes),
        },
        "scope": {
            "added_tasks": 20,
            "train_episodes": len(receipts),
            "train_groups_observed": len({r["group_id"] for r in receipts}),
            "train_parquet_bytes": total_bytes,
            "validation_payloads_or_labels_read": False,
            "prior_or_reserved_episode_labels_read": False,
            "video_or_image_payloads_read": False,
            "model_fit_or_evaluation": False,
            "gpu_used": False,
            "paid_compute_used": False,
        },
        "pooled_train": {
            "episodes": len(receipts),
            "frames": sum(value["frames"] for value in per_task.values()),
            "action_value_count": sum(value["action_value_count"] for value in per_task.values()),
            "finite_action_values": sum(
                value["finite_action_values"] for value in per_task.values()
            ),
            "base_motion_active_frames": sum(
                value["base_motion_active_frames"] for value in per_task.values()
            ),
            "reward_positive_frames": sum(
                value["reward_positive_frames"] for value in per_task.values()
            ),
            "reward_nonzero_frames": sum(
                value["reward_nonzero_frames"] for value in per_task.values()
            ),
            "reward_sum": sum(value["reward_sum"] for value in per_task.values()),
            "done_true_frames": sum(value["done_true_frames"] for value in per_task.values()),
            "episodes_with_done_only_at_final_frame": sum(
                value["done_true_only_at_final_frame_episodes"] for value in per_task.values()
            ),
        },
        "per_task_train": dict(sorted(per_task.items())),
        "episode_receipts": sorted(
            receipts, key=lambda item: (item["partition"], item["task"], item["episode_index"])
        ),
        "training_parquet_dir": str(parquet_root),
    }
    result_path = output_dir / "result.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group-result", type=Path, required=True)
    parser.add_argument("--group-rows", type=Path, required=True)
    parser.add_argument("--combined-split", type=Path, required=True)
    parser.add_argument("--source-files", type=Path)
    parser.add_argument("--source-files-output", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    result, rows, split = _read_inputs(args.group_result, args.group_rows, args.combined_split)
    selected = select_extended_train_rows(result, rows, split)
    if args.preflight_only:
        if (
            args.source_files_output is None
            or args.source_files is not None
            or args.output_dir is not None
        ):
            parser.error("preflight requires --source-files-output only")
        if args.source_files_output.exists():
            raise FileExistsError(
                f"refusing to overwrite source listing: {args.source_files_output}"
            )
        listing = list_source_files(selected)
        args.source_files_output.parent.mkdir(parents=True, exist_ok=True)
        args.source_files_output.write_text(json.dumps(listing, indent=2) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "train_episodes": len(selected),
                    "train_groups": len({row["group_id"] for row in selected}),
                    "file_count": listing["file_count"],
                    "aggregate_bytes": listing["aggregate_bytes"],
                    "output": str(args.source_files_output),
                }
            ),
            flush=True,
        )
        return
    if args.source_files is None or args.output_dir is None or args.source_files_output is not None:
        parser.error("audit requires --source-files and --output-dir")
    result = audit_targets(
        group_result_path=args.group_result,
        group_rows_path=args.group_rows,
        combined_split_path=args.combined_split,
        source_files_path=args.source_files,
        output_dir=args.output_dir,
        workers=args.workers,
    )
    print(json.dumps({"status": result["status"], **result["scope"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
