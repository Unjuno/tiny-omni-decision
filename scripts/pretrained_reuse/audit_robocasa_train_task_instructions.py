"""Check TRAIN-only RoboCasa task-description IDs against pinned task text."""

from __future__ import annotations

import argparse
import json
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scripts.pretrained_reuse.audit_robocasa365_pretrain_groups import (
    REPO_ID,
    REVISION,
    sha256_bytes,
)
from scripts.pretrained_reuse.audit_robocasa_multitask_train_action_support import (
    select_frozen_train_rows,
)

MAX_TASK_LIST_BYTES = 100_000


def parse_task_list(raw: bytes) -> dict[int, str]:
    result: dict[int, str] = {}
    for line_number, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        item = json.loads(line)
        task_index = item.get("task_index")
        text = item.get("task")
        if not isinstance(task_index, int) or task_index < 0:
            raise ValueError(f"invalid task_index on tasks.jsonl line {line_number}")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"invalid task text on tasks.jsonl line {line_number}")
        if task_index in result:
            raise ValueError(f"duplicate task_index in tasks.jsonl: {task_index}")
        result[task_index] = text.strip()
    if not result:
        raise ValueError("pinned tasks.jsonl has no task descriptions")
    return result


def validate_task_ids(
    *,
    task_indices: set[int],
    task_name_ids: set[int],
    task_description_ids: set[int],
    task_text_by_id: dict[int, str],
) -> None:
    all_ids = task_indices | task_name_ids | task_description_ids
    missing = sorted(all_ids - task_text_by_id.keys())
    if missing:
        raise ValueError(f"TRAIN annotations reference absent task text IDs: {missing}")
    if not task_description_ids:
        raise ValueError("TRAIN episodes contain no task_description annotation")


def _frame_counts(counter: Counter[int], text_by_id: dict[int, str]) -> list[dict[str, Any]]:
    return [
        {"id": index, "text": text_by_id[index], "frames": count}
        for index, count in sorted(counter.items())
    ]


def _instruction_support(
    *,
    episodes: Counter[int],
    groups: dict[int, set[str]],
    frames: Counter[int],
    text_by_id: dict[int, str],
) -> list[dict[str, Any]]:
    return [
        {
            "id": index,
            "text": text_by_id[index],
            "episodes": episodes[index],
            "groups": len(groups[index]),
            "frames": frames[index],
        }
        for index in sorted(text_by_id)
        if episodes[index]
    ]


def _download_task_list(path: str) -> bytes:
    url = (
        f"https://huggingface.co/datasets/{REPO_ID}/resolve/{REVISION}/"
        f"{urllib.parse.quote(path, safe='/')}?download=true"
    )
    request = urllib.request.Request(
        url, headers={"User-Agent": "tiny-omni-train-task-instruction-audit/1"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        raw = response.read(MAX_TASK_LIST_BYTES + 1)
    if len(raw) > MAX_TASK_LIST_BYTES:
        raise ValueError(f"pinned tasks.jsonl exceeds metadata byte cap: {path}")
    return raw


def run_audit(
    *,
    group_result_path: Path,
    group_rows_paths: list[Path],
    action_schema_result_path: Path,
    parquet_root: Path,
    output_dir: Path,
) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing attempt: {output_dir}")
    group_result = json.loads(group_result_path.read_text(encoding="utf-8"))
    schema_result = json.loads(action_schema_result_path.read_text(encoding="utf-8"))
    if group_result.get("source", {}).get("revision") != REVISION:
        raise ValueError("group inventory revision mismatch")
    if schema_result.get("source", {}).get("revision") != REVISION:
        raise ValueError("action schema revision mismatch")
    expected_tasks = {
        (item["partition"], item["task"]) for item in group_result["selection"]["tasks"]
    }
    if len(expected_tasks) != 40 or {
        (item["partition"], item["task"]) for item in schema_result["tasks"]
    } != expected_tasks:
        raise ValueError("input task selection differs from the frozen 40-task cohort")
    rows = [
        json.loads(line)
        for path in group_rows_paths
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    if {(row["source_path"].split("/")[1], row["task"]) for row in rows} != expected_tasks:
        raise ValueError("group rows differ from the frozen task selection")
    split = group_result["split"]
    train_rows = select_frozen_train_rows(
        rows,
        set(split["train_groups"]),
        set(split["validation_groups"]),
        expected_candidate_groups=split["candidate_unique_groups"],
        expected_fresh_groups=split["fresh_unique_groups"],
    )

    import pyarrow.parquet as pq

    output_dir.mkdir(parents=True)
    metadata_root = output_dir / "task-lists"
    per_task: dict[str, dict[str, Any]] = {}
    task_receipts: list[dict[str, Any]] = []
    for partition, task in sorted(expected_tasks):
        examples = [
            row
            for row in train_rows
            if row["source_path"].split("/")[1] == partition and row["task"] == task
        ]
        if not examples:
            raise ValueError(f"frozen TRAIN split has no episodes for {partition}/{task}")
        version = examples[0]["source_path"].split("/lerobot/extras/")[0]
        info_path = f"{version}/lerobot/meta/tasks.jsonl"
        raw = _download_task_list(info_path)
        task_text_by_id = parse_task_list(raw)
        save_path = metadata_root / partition / task / "tasks.jsonl"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_bytes(raw)

        task_index_counts: Counter[int] = Counter()
        task_name_counts: Counter[int] = Counter()
        description_counts: Counter[int] = Counter()
        description_episodes: Counter[int] = Counter()
        description_groups: dict[int, set[str]] = defaultdict(set)
        episode_description_ids: dict[int, set[int]] = defaultdict(set)
        episode_name_ids: dict[int, set[int]] = defaultdict(set)
        frames = 0
        for row in examples:
            parquet_path = (
                parquet_root
                / partition
                / task
                / f"episode_{row['episode_index']:06d}.parquet"
            )
            if not parquet_path.is_file():
                raise FileNotFoundError(f"frozen TRAIN Parquet absent: {parquet_path}")
            table = pq.read_table(
                parquet_path,
                columns=[
                    "episode_index",
                    "task_index",
                    "annotation.human.task_name",
                    "annotation.human.task_description",
                ],
            )
            if set(table["episode_index"].to_pylist()) != {row["episode_index"]}:
                raise ValueError("TRAIN Parquet episode identity mismatch")
            idxs = {int(x) for x in table["task_index"].to_pylist()}
            names = {int(x) for x in table["annotation.human.task_name"].to_pylist()}
            descriptions = {
                int(x)
                for x in table["annotation.human.task_description"].to_pylist()
            }
            validate_task_ids(
                task_indices=idxs,
                task_name_ids=names,
                task_description_ids=descriptions,
                task_text_by_id=task_text_by_id,
            )
            if len(idxs) != 1:
                raise ValueError("TRAIN episode has multiple task_index values")
            task_index_counts.update(int(x) for x in table["task_index"].to_pylist())
            task_name_counts.update(int(x) for x in table["annotation.human.task_name"].to_pylist())
            description_counts.update(
                int(x) for x in table["annotation.human.task_description"].to_pylist()
            )
            episode_description_ids[row["episode_index"]].update(descriptions)
            episode_name_ids[row["episode_index"]].update(names)
            frames += table.num_rows
            for description_id in descriptions:
                description_episodes[description_id] += 1
                description_groups[description_id].add(row["group_id"])

        task_receipts.append(
            {
                "partition": partition,
                "task": task,
                "path": info_path,
                "bytes": len(raw),
                "sha256": sha256_bytes(raw),
                "instruction_table_rows": len(task_text_by_id),
            }
        )

        per_task[f"{partition}/{task}"] = {
            "train_episodes": len(examples),
            "train_groups": len({row["group_id"] for row in examples}),
            "train_frames": frames,
            "task_index_frame_counts": _frame_counts(task_index_counts, task_text_by_id),
            "task_name_frame_counts": _frame_counts(task_name_counts, task_text_by_id),
            "task_description_frame_counts": _frame_counts(
                description_counts, task_text_by_id
            ),
            "task_description_support": _instruction_support(
                episodes=description_episodes,
                groups=description_groups,
                frames=description_counts,
                text_by_id=task_text_by_id,
            ),
            "episodes_with_one_description_id": sum(
                len(values) == 1 for values in episode_description_ids.values()
            ),
            "episodes_with_multiple_description_ids": sum(
                len(values) > 1 for values in episode_description_ids.values()
            ),
            "episodes_with_one_task_name_id": sum(
                len(values) == 1 for values in episode_name_ids.values()
            ),
        }

    result = {
        "status": "TRAIN_ONLY_TASK_INSTRUCTION_ID_MAPPING_AUDIT_NOT_MODEL_QUALITY",
        "source": {"repo_id": REPO_ID, "revision": REVISION},
        "input_hashes": {
            "combined_group_result": sha256_bytes(group_result_path.read_bytes()),
            "action_schema_result": sha256_bytes(action_schema_result_path.read_bytes()),
            "group_rows": [sha256_bytes(path.read_bytes()) for path in group_rows_paths],
        },
        "frozen_split": {
            "train_groups": len(split["train_groups"]),
            "validation_groups": len(split["validation_groups"]),
            "train_episodes": len(train_rows),
            "validation_payload_or_target_values_read": False,
        },
        "scope": {
            "selected_tasks": len(per_task),
            "task_instruction_metadata_files": len(task_receipts),
            "train_parquet_frames_read": sum(item["train_frames"] for item in per_task.values()),
            "train_only": True,
            "validation_labels_or_media_read": False,
            "video_payloads_read": False,
            "model_fit_or_evaluation": False,
            "gpu_used": False,
        },
        "per_task": dict(sorted(per_task.items())),
        "task_list_receipts": sorted(task_receipts, key=lambda x: (x["partition"], x["task"])),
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
    parser.add_argument("--parquet-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = run_audit(
        group_result_path=args.group_result,
        group_rows_paths=args.group_rows,
        action_schema_result_path=args.action_schema_result,
        parquet_root=args.parquet_root,
        output_dir=args.output_dir,
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "tasks": result["scope"]["selected_tasks"],
                "train_episodes": result["frozen_split"]["train_episodes"],
                "instruction_files": result["scope"]["task_instruction_metadata_files"],
                "validation_read": result["scope"]["validation_labels_or_media_read"],
                "gpu_used": result["scope"]["gpu_used"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
