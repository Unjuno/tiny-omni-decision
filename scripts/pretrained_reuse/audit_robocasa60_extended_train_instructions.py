"""Audit task-instruction coverage for the frozen added-task RoboCasa TRAIN set."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import requests

from scripts.pretrained_reuse.audit_robocasa365_extended_train_targets import (
    COMBINED_SPLIT_SHA256,
    EXTENSION_RESULT_SHA256,
    EXTENSION_ROWS_SHA256,
    select_extended_train_rows,
    validate_source_file_manifest,
)
from scripts.pretrained_reuse.audit_robocasa365_pretrain_groups import (
    REPO_ID,
    REVISION,
    sha256_bytes,
)
from scripts.pretrained_reuse.audit_robocasa365_train_media_alignment import (
    _tree_files,
    sha256_file,
)
from scripts.pretrained_reuse.audit_robocasa_multitask_train_action_support import (
    parquet_source_path,
)
from scripts.pretrained_reuse.audit_robocasa_train_task_instructions import (
    parse_task_list,
    validate_task_ids,
)

SOURCE_FILES_SHA256 = "e207882e6fef1d0d474c64e97fc74913ce075f8f06a039aed8fd5f8f04a60027"
MAX_TASK_LIST_BYTES = 100_000


def _read_task_texts(
    session: requests.Session, base_path: str
) -> tuple[dict[int, str], dict[str, Any]]:
    task_path = f"{base_path}/lerobot/meta/tasks.jsonl"
    files = _tree_files(session, base_path)
    record = files.get(task_path)
    if record is None:
        raise ValueError(f"pinned task list missing from Hub tree: {task_path}")
    expected_size = record.get("size")
    expected_git_blob_sha1 = record.get("oid")
    if not isinstance(expected_size, int) or expected_size < 0:
        raise ValueError(f"pinned task list has invalid size: {task_path}")
    if not isinstance(expected_git_blob_sha1, str) or len(expected_git_blob_sha1) != 40:
        raise ValueError(f"pinned task list lacks a Git blob SHA-1: {task_path}")
    if expected_size > MAX_TASK_LIST_BYTES:
        raise ValueError(f"pinned task list exceeds 100 KB: {task_path}")
    url = f"https://huggingface.co/datasets/{REPO_ID}/resolve/{REVISION}/{task_path}?download=true"
    response = session.get(url, timeout=(30, 60))
    response.raise_for_status()
    raw = response.content
    blob = b"blob " + str(len(raw)).encode() + b"\0" + raw
    actual_git_blob_sha1 = hashlib.sha1(blob, usedforsecurity=False).hexdigest()
    if len(raw) != expected_size or actual_git_blob_sha1 != expected_git_blob_sha1:
        raise ValueError(f"pinned task list size/Git blob SHA-1 mismatch: {task_path}")
    return parse_task_list(raw), {
        "path": task_path,
        "bytes": len(raw),
        "git_blob_sha1": expected_git_blob_sha1,
        "content_sha256": sha256_bytes(raw),
        "task_text_count": len(parse_task_list(raw)),
    }


def _parquet_instruction_ids(path: Path) -> dict[str, set[int]]:
    table = pq.read_table(
        path,
        columns=[
            "task_index",
            "annotation.human.task_name",
            "annotation.human.task_description",
        ],
    )
    return {
        "task_index": set(int(value) for value in table["task_index"].unique().to_pylist()),
        "task_name": set(
            int(value) for value in table["annotation.human.task_name"].unique().to_pylist()
        ),
        "task_description": set(
            int(value)
            for value in table["annotation.human.task_description"].unique().to_pylist()
        ),
    }


def audit(
    *,
    group_result_path: Path,
    group_rows_path: Path,
    split_path: Path,
    source_files_path: Path,
    parquet_root: Path,
    output_dir: Path,
) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite output directory: {output_dir}")
    expected = (
        (group_result_path, EXTENSION_RESULT_SHA256),
        (group_rows_path, EXTENSION_ROWS_SHA256),
        (split_path, COMBINED_SPLIT_SHA256),
        (source_files_path, SOURCE_FILES_SHA256),
    )
    for path, digest in expected:
        if sha256_file(path) != digest:
            raise ValueError(f"frozen input SHA-256 mismatch: {path}")

    group_result = json.loads(group_result_path.read_text(encoding="utf-8"))
    group_rows = [
        json.loads(line)
        for line in group_rows_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    split = json.loads(split_path.read_text(encoding="utf-8"))
    selected = select_extended_train_rows(group_result, group_rows, split)
    source_manifest = json.loads(source_files_path.read_text(encoding="utf-8"))
    parquet_receipts = validate_source_file_manifest(source_manifest, selected)

    task_rows: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in selected:
        partition = row["source_path"].split("/")[1]
        task_rows[(partition, row["task"])].append(row)
    if len(task_rows) != 20:
        raise ValueError(f"expected 20 frozen added tasks, got {len(task_rows)}")

    session = requests.Session()
    session.headers["User-Agent"] = "tiny-omni-robocasa60-instruction-audit/1"
    task_lists: dict[tuple[str, str], dict[int, str]] = {}
    task_list_receipts = []
    by_task: dict[str, Any] = {}
    text_episodes: dict[tuple[str, str], set[tuple[str, str, int]]] = defaultdict(set)
    text_groups: dict[tuple[str, str], set[str]] = defaultdict(set)
    text_frames: Counter[tuple[str, str]] = Counter()
    total_frames = 0
    resolved_episodes = 0
    one_description = 0
    multiple_descriptions = 0
    per_task_support = []

    for key in sorted(task_rows):
        partition, task = key
        rows = task_rows[key]
        base_paths = {row["source_path"].split("/lerobot/extras/")[0] for row in rows}
        if len(base_paths) != 1:
            raise ValueError(f"one task unexpectedly spans multiple task versions: {key}")
        text_by_id, task_receipt = _read_task_texts(session, next(iter(base_paths)))
        task_lists[key] = text_by_id
        task_list_receipts.append({"partition": partition, "task": task, **task_receipt})

        description_episodes: Counter[int] = Counter()
        description_groups: dict[int, set[str]] = defaultdict(set)
        description_frames: Counter[int] = Counter()
        task_index_ids: set[int] = set()
        task_name_ids: set[int] = set()
        task_description_ids: set[int] = set()
        episode_description_counts = []
        frames = 0
        for row in sorted(rows, key=lambda item: item["episode_index"]):
            remote = parquet_source_path(row)
            receipt = parquet_receipts[remote]
            local = parquet_root / partition / task / f"episode_{row['episode_index']:06d}.parquet"
            if (
                not local.is_file()
                or local.stat().st_size != receipt["bytes"]
                or sha256_file(local) != receipt["sha256"]
            ):
                raise ValueError(f"local TRAIN Parquet failed its pinned receipt: {local}")
            ids = _parquet_instruction_ids(local)
            validate_task_ids(
                task_indices=ids["task_index"],
                task_name_ids=ids["task_name"],
                task_description_ids=ids["task_description"],
                task_text_by_id=text_by_id,
            )
            if len(ids["task_description"]) == 1:
                one_description += 1
            else:
                multiple_descriptions += 1
            episode_description_counts.append(len(ids["task_description"]))
            task_index_ids.update(ids["task_index"])
            task_name_ids.update(ids["task_name"])
            task_description_ids.update(ids["task_description"])
            table = pq.read_table(local, columns=["annotation.human.task_description"])
            counts = Counter(int(v) for v in table.column(0).to_pylist())
            frames += table.num_rows
            total_frames += table.num_rows
            for description_id, count in counts.items():
                description_episodes[description_id] += 1
                description_groups[description_id].add(row["group_id"])
                description_frames[description_id] += count
                text = text_by_id[description_id]
                text_key = (task, " ".join(text.casefold().split()))
                text_episodes[text_key].add((partition, task, row["episode_index"]))
                text_groups[text_key].add(row["group_id"])
                text_frames[text_key] += count

        resolved_episodes += len(rows)
        support = [
            {
                "id": index,
                "text": text_by_id[index],
                "episodes": description_episodes[index],
                "groups": len(description_groups[index]),
                "frames": description_frames[index],
            }
            for index in sorted(description_episodes)
        ]
        by_task[f"{partition}/{task}"] = {
            "train_episodes": len(rows),
            "train_groups": len({row["group_id"] for row in rows}),
            "train_frames": frames,
            "task_index_ids": sorted(task_index_ids),
            "task_name_ids": sorted(task_name_ids),
            "task_description_ids": sorted(task_description_ids),
            "unique_description_texts": len({text_by_id[i] for i in task_description_ids}),
            "description_support": support,
        }
        per_task_support.extend(
            {"task": f"{partition}/{task}", **item} for item in support
        )

    text_support = [
        {
            "task": task,
            "text": text,
            "episodes": len(text_episodes[(task, text)]),
            "groups": len(text_groups[(task, text)]),
            "frames": text_frames[(task, text)],
        }
        for task, text in sorted(text_episodes)
    ]
    one_episode_one_group = sum(
        item["episodes"] == 1 and item["groups"] == 1 for item in text_support
    )
    output_dir.mkdir(parents=True)
    result = {
        "status": "TRAIN_ONLY_EXTENDED_TASK_INSTRUCTION_SUPPORT_NOT_MODEL_QUALITY",
        "source": {"repo_id": REPO_ID, "revision": REVISION, "license": "CC BY 4.0"},
        "inputs": {
            "group_result_sha256": EXTENSION_RESULT_SHA256,
            "group_rows_sha256": EXTENSION_ROWS_SHA256,
            "combined_split_sha256": COMBINED_SPLIT_SHA256,
            "source_file_manifest_sha256": SOURCE_FILES_SHA256,
        },
        "scope": {
            "tasks": len(task_rows),
            "train_episodes": resolved_episodes,
            "train_frames": total_frames,
            "episodes_with_one_description_id": one_description,
            "episodes_with_multiple_description_ids": multiple_descriptions,
            "unique_task_description_texts": len(text_support),
            "descriptions_in_one_episode_and_one_group": one_episode_one_group,
            "validation_or_prior_labels_read": False,
            "video_payloads_read": False,
            "model_fit_or_evaluation": False,
            "gpu_used": False,
            "paid_compute_used": False,
        },
        "task_list_receipts": sorted(
            task_list_receipts,
            key=lambda item: (item["partition"], item["task"]),
        ),
        "per_task": by_task,
        "instruction_support": text_support,
        "training_parquet_dir": str(parquet_root),
    }
    output_path = output_dir / "result.json"
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group-result", type=Path, required=True)
    parser.add_argument("--group-rows", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--source-files", type=Path, required=True)
    parser.add_argument("--parquet-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = audit(
        group_result_path=args.group_result,
        group_rows_path=args.group_rows,
        split_path=args.split,
        source_files_path=args.source_files,
        parquet_root=args.parquet_root,
        output_dir=args.output_dir,
    )
    print(json.dumps(result["scope"], indent=2))


if __name__ == "__main__":
    main()
