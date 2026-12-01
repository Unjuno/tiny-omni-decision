"""Prepare fixed, scene-split RoboCasa video/state/instruction windows."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from pathlib import Path
from typing import Any

import numpy as np

CONTEXT_INDICES = (-60, -40, -20, 0)
QUERY_STEP = 20
FUTURE_OFFSET = 20
VIDEO_KEY = "robot0_agentview_left"


def sample_query_frames(length: int) -> list[tuple[int, tuple[int, ...], int]]:
    """Return current query, four 1 Hz history indices, and future-state index."""
    if length < 0:
        raise ValueError("length cannot be negative")
    result = []
    for query in range(60, length - FUTURE_OFFSET, QUERY_STEP):
        history = tuple(query + offset for offset in CONTEXT_INDICES)
        if history[0] < 0 or query + FUTURE_OFFSET >= length:
            raise AssertionError("temporal window escaped episode bounds")
        result.append((query, history, query + FUTURE_OFFSET))
    return result


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_task_map(archive: tarfile.TarFile) -> dict[int, str]:
    stream = archive.extractfile("lerobot/meta/tasks.jsonl")
    if stream is None:
        raise ValueError("missing lerobot/meta/tasks.jsonl")
    return {
        int(row["task_index"]): str(row["task"])
        for row in map(json.loads, stream.read().decode("utf-8").splitlines())
    }


def _episode_table(archive: tarfile.TarFile, task: str, episode_index: int) -> dict[str, Any]:
    import pyarrow.parquet as pq

    member_name = f"lerobot/data/chunk-000/episode_{episode_index:06d}.parquet"
    stream = archive.extractfile(member_name)
    if stream is None:
        raise ValueError(f"missing Parquet member {member_name}")
    table = pq.read_table(stream)
    rows = table.to_pydict()
    row_count = table.num_rows
    if rows["episode_index"] != [episode_index] * row_count:
        raise ValueError(f"episode_index mismatch in {task}/{episode_index}")
    if rows["frame_index"] != list(range(row_count)):
        raise ValueError(f"non-contiguous frame index in {task}/{episode_index}")
    if len(set(rows["task_index"])) != 1:
        raise ValueError(f"task_index changes within {task}/{episode_index}")
    if len(rows["action"]) != row_count or len(rows["observation.state"]) != row_count:
        raise ValueError(f"action/state length mismatch in {task}/{episode_index}")
    return rows


def resolve_stage_label(
    stage_values: list[Any] | None,
    stage_name_values: list[Any] | None,
    query: int,
    task_map: dict[int, str],
    stage_names_by_id: dict[int, str],
    *,
    enabled: bool,
) -> tuple[int | None, str | None]:
    """Resolve an optional source-local stage ID for a sampled frame."""
    if not enabled:
        return None, None
    stage_id = None
    stage_name = None
    if stage_values is not None and stage_values[query] is not None:
        stage_id = int(stage_values[query])
        if stage_id not in task_map:
            raise ValueError(f"stage ID missing from task map: {stage_id}")
        stage_name = task_map[stage_id]
        previous = stage_names_by_id.setdefault(stage_id, stage_name)
        if previous != stage_name:
            raise ValueError(f"stage ID collision: {stage_id}")
    if stage_name_values is not None and stage_name_values[query] is not None:
        subtask_name_id = int(stage_name_values[query])
        if subtask_name_id not in task_map:
            raise ValueError("subtask-name ID missing from task map")
    return stage_id, stage_name


def prepare_samples(
    archives: list[tuple[str, Path]],
    manifest_path: Path,
    output_dir: Path,
    *,
    stage_label_origin: str = "simulator-derived; masked when absent",
    include_stage_labels: bool = True,
) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(output_dir)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("source_repository_revision") != "e1e5355827e76b937255d252d053017e9a225bbd":
        raise ValueError("unexpected pinned RoboCasa source revision")
    expected_hashes = {
        receipt["task"]: receipt["sha256"] for receipt in manifest["archive_receipts"]
    }
    episode_split = {(row["task"], row["episode_index"]): row for row in manifest["episodes"]}
    arrays: dict[str, list[Any]] = {
        "video_frame_indices": [],
        "state_sequences": [],
        "action_targets": [],
        "future_action_targets": [],
        "future_state_targets": [],
        "stage_ids": [],
    }
    records: list[dict[str, Any]] = []
    stage_names_by_id: dict[int, str] = {}

    for task, archive_path in archives:
        if task not in expected_hashes:
            raise ValueError(f"task absent from frozen split manifest: {task}")
        if _file_sha256(archive_path) != expected_hashes[task]:
            raise ValueError(f"archive SHA-256 mismatch for {task}")
        with tarfile.open(archive_path, "r") as archive:
            task_map = _load_task_map(archive)
            expected_episodes = sorted(
                episode_index for task_name, episode_index in episode_split if task_name == task
            )
            for episode_index in expected_episodes:
                episode = episode_split[(task, episode_index)]
                rows = _episode_table(archive, task, episode_index)
                description_ids = rows.get("annotation.human.task_description")
                if description_ids is None or len(set(description_ids)) != 1:
                    raise ValueError(f"task description varies/missing in {task}/{episode_index}")
                description_id = int(description_ids[0])
                if description_id not in task_map:
                    raise ValueError(
                        f"task description ID missing from task map: {task}/{episode_index}"
                    )
                instruction = task_map[description_id]
                states = np.asarray(rows["observation.state"], dtype=np.float32)
                actions = np.asarray(rows["action"], dtype=np.float32)
                if states.ndim != 2 or states.shape[1] != 16:
                    raise ValueError(f"unexpected state shape in {task}/{episode_index}")
                if actions.ndim != 2 or actions.shape[1] != 12:
                    raise ValueError(f"unexpected action shape in {task}/{episode_index}")
                stage_values = rows.get("annotation.human.subtask_stage")
                stage_name_values = rows.get("annotation.human.subtask_name")
                query_specs = sample_query_frames(len(states))
                for query, history, future in query_specs:
                    stage_id, stage_name = resolve_stage_label(
                        stage_values,
                        stage_name_values,
                        query,
                        task_map,
                        stage_names_by_id,
                        enabled=include_stage_labels,
                    )
                    arrays["video_frame_indices"].append(history)
                    arrays["state_sequences"].append(states[list(history)])
                    arrays["action_targets"].append(actions[query])
                    arrays["future_action_targets"].append(actions[future])
                    arrays["future_state_targets"].append(states[future])
                    arrays["stage_ids"].append(-1 if stage_id is None else stage_id)
                    records.append(
                        {
                            "sample_id": f"{task}:{episode_index:06d}:{query:06d}",
                            "task": task,
                            "episode_index": episode_index,
                            "query_frame_index": query,
                            "history_frame_indices": list(history),
                            "future_frame_index": future,
                            "video_key": VIDEO_KEY,
                            "layout_id": episode["layout_id"],
                            "style_id": episode["style_id"],
                            "scene_group": episode["scene_group"],
                            "split": episode["split"],
                            "instruction": instruction,
                            "stage_id": stage_id,
                            "stage_name": stage_name,
                        }
                    )

    train_stage_ids = sorted(
        {
            int(row["stage_id"])
            for row in records
            if row["split"] == "train" and row["stage_id"] is not None
        }
    )
    validation_stage_ids = {
        int(row["stage_id"])
        for row in records
        if row["split"] == "validation" and row["stage_id"] is not None
    }
    if not validation_stage_ids <= set(train_stage_ids):
        raise ValueError("validation contains a stage label absent from train")
    if not records:
        raise ValueError("no temporal examples were generated")
    effective_stage_label_origin = (
        stage_label_origin
        if include_stage_labels
        else "disabled for this corpus; stage targets are not part of the task"
    )

    output_dir.mkdir(parents=True)
    np.savez_compressed(
        output_dir / "targets-and-inputs.npz",
        video_frame_indices=np.asarray(arrays["video_frame_indices"], dtype=np.int32),
        state_sequences=np.asarray(arrays["state_sequences"], dtype=np.float32),
        action_targets=np.asarray(arrays["action_targets"], dtype=np.float32),
        future_action_targets=np.asarray(arrays["future_action_targets"], dtype=np.float32),
        future_state_targets=np.asarray(arrays["future_state_targets"], dtype=np.float32),
        stage_ids=np.asarray(arrays["stage_ids"], dtype=np.int32),
    )
    (output_dir / "records.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in records),
        encoding="utf-8",
    )
    stage_vocab = {str(stage_id): stage_names_by_id[stage_id] for stage_id in train_stage_ids}
    config = {
        "schema_version": 1,
        "split_manifest_sha256": _file_sha256(manifest_path),
        "split_hash": manifest["split_hash"],
        "archive_sha256": expected_hashes,
        "video_key": VIDEO_KEY,
        "context_indices": list(CONTEXT_INDICES),
        "query_step_frames": QUERY_STEP,
        "future_offset_frames": FUTURE_OFFSET,
        "action_targets_offset_frames": 0,
        "future_action_targets_offset_frames": FUTURE_OFFSET,
        "video_fps": 20,
        "samples": len(records),
        "train_samples": sum(row["split"] == "train" for row in records),
        "validation_samples": sum(row["split"] == "validation" for row in records),
        "target_samples": sum(row["split"] == "target" for row in records),
        "stage_vocabulary_train_only": stage_vocab,
        "stage_label_origin": effective_stage_label_origin,
        "stage_labels_included": include_stage_labels,
        "sampling_without_replacement": True,
    }
    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", action="append", required=True, metavar="TASK=PATH")
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--disable-stage-labels",
        action="store_true",
        help="Ignore source-local stage IDs when stage labels are not part of the task.",
    )
    args = parser.parse_args()
    archives = []
    for item in args.archive:
        task, separator, raw_path = item.partition("=")
        if not separator or not task or not raw_path:
            parser.error("--archive values must have the form TASK=PATH")
        archives.append((task, Path(raw_path)))
    config = prepare_samples(
        archives,
        args.split_manifest,
        args.output,
        include_stage_labels=not args.disable_stage_labels,
    )
    print(
        json.dumps(
            {key: config[key] for key in ("samples", "train_samples", "validation_samples")},
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
