"""Audit RoboCasa TRAIN-only action targets for one frozen PRETRAIN task."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from scripts.pretrained_reuse.audit_robocasa365_pretrain_groups import (
    REPO_ID,
    REVISION,
    sha256_bytes,
)

MAX_PARQUET_BYTES = 2_000_000
USER_AGENT = "tiny-omni-decision-train-data-screen/1"


def select_train_episode_rows(
    group_rows: list[dict[str, Any]],
    train_groups: set[str],
    validation_groups: set[str],
    *,
    task: str,
) -> list[dict[str, Any]]:
    if train_groups & validation_groups:
        raise ValueError("frozen train and validation group sets overlap")
    if not task or "/" in task:
        raise ValueError("task must be a single PRETRAIN task directory name")
    selected: list[dict[str, Any]] = []
    seen: set[int] = set()
    for row in group_rows:
        if row.get("task") != task:
            continue
        source_path = row.get("source_path", "")
        if not source_path.startswith("pretrain/composite/"):
            raise ValueError("only the frozen composite PRETRAIN source is allowed")
        if f"/composite/{task}/" not in source_path:
            raise ValueError("episode metadata path does not match selected task")
        group_id = row.get("group_id")
        episode_index = row.get("episode_index")
        if not isinstance(episode_index, int) or episode_index < 0:
            raise ValueError("episode_index must be a non-negative integer")
        if episode_index in seen:
            raise ValueError("duplicate episode index in task group rows")
        seen.add(episode_index)
        if group_id in train_groups:
            selected.append(row)
        elif group_id in validation_groups:
            continue
        else:
            # Groups present in the candidate rows but absent from the frozen
            # split are prior-archive overlaps or explicitly reserved IDs.
            continue
    if not selected:
        raise ValueError("no TRAIN episodes remain for the selected task")
    return sorted(selected, key=lambda row: row["episode_index"])


def summarize_matrix(rows: list[list[float]], *, decimals: int = 5) -> dict[str, Any]:
    array = np.asarray(rows, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] == 0:
        raise ValueError("expected a non-empty rectangular matrix")
    finite = np.isfinite(array)
    safe = np.where(finite, array, np.nan)
    with np.errstate(invalid="ignore"):
        std = np.nanstd(safe, axis=0)
        means = np.nanmean(safe, axis=0)
        minima = np.nanmin(safe, axis=0)
        maxima = np.nanmax(safe, axis=0)
    unique = [
        len(np.unique(np.round(array[finite[:, i], i], decimals))) for i in range(array.shape[1])
    ]
    return {
        "rows": int(array.shape[0]),
        "dimensions": int(array.shape[1]),
        "finite_fraction_by_dimension": finite.mean(axis=0).tolist(),
        "mean_by_dimension": means.tolist(),
        "std_by_dimension": std.tolist(),
        "min_by_dimension": minima.tolist(),
        "max_by_dimension": maxima.tolist(),
        "unique_values_rounded_by_dimension": unique,
        "constant_dimensions_std_le_1e-8": [int(i) for i, value in enumerate(std) if value <= 1e-8],
    }


def summarize_action_modes(action_rows: list[list[float]]) -> dict[str, Any]:
    actions = np.asarray(action_rows, dtype=np.float64)
    if actions.ndim != 2 or actions.shape[0] == 0 or actions.shape[1] != 12:
        raise ValueError("expected non-empty 12-dimensional action rows")
    if not np.isfinite(actions[:, [4, 11]]).all():
        raise ValueError("action mode components must be finite")
    control_mode = Counter(np.rint(actions[:, 4]).astype(int).tolist())
    gripper = np.rint(actions[:, 11]).astype(int)
    gripper_counts = Counter(gripper.tolist())
    return {
        "control_mode_index": 4,
        "control_mode_counts": {
            str(key): int(value) for key, value in sorted(control_mode.items())
        },
        "gripper_close_index": 11,
        "gripper_close_command_counts": {
            str(key): int(value) for key, value in sorted(gripper_counts.items())
        },
    }


def summarize_retained_action_modes(result_path: Path, output_path: Path) -> dict[str, Any]:
    import pyarrow.parquet as pq

    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite existing summary: {output_path}")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if result.get("scope", {}).get("validation_label_values_read") is not False:
        raise ValueError("retained result does not certify TRAIN-only label access")
    data_dir = Path(result["training_parquet_dir"])
    all_actions: list[list[float]] = []
    episode_details: list[dict[str, Any]] = []
    for receipt in result["episode_receipts"]:
        episode_index = receipt["episode_index"]
        path = data_dir / f"episode_{episode_index:06d}.parquet"
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != receipt["parquet_sha256"]:
            raise ValueError(f"retained TRAIN parquet hash mismatch: {episode_index}")
        table = pq.read_table(path, columns=["action"])
        actions = [list(row) for row in table.column("action").to_pylist()]
        if len(actions) != receipt["frames"]:
            raise ValueError(f"retained TRAIN parquet frame count mismatch: {episode_index}")
        series = summarize_action_modes(actions)
        gripper = np.rint(np.asarray(actions, dtype=np.float64)[:, 11]).astype(int)
        episode_details.append(
            {
                "episode_index": episode_index,
                "frames": len(actions),
                "sha256": digest,
                "gripper_close_command_counts": series["gripper_close_command_counts"],
                "within_episode_command_transitions": int(np.count_nonzero(np.diff(gripper))),
            }
        )
        all_actions.extend(actions)
    summary = summarize_action_modes(all_actions)
    summary.update(
        {
            "status": "TRAIN_ONLY_RETAINED_ACTION_EVENT_SUMMARY",
            "source": result["source"],
            "input_result_sha256": hashlib.sha256(result_path.read_bytes()).hexdigest(),
            "scope": {
                "train_episodes": len(episode_details),
                "train_frames": len(all_actions),
                "all_train_parquet_hashes_verified": True,
                "validation_payloads_read": False,
            },
            "within_episode_command_transitions": sum(
                episode["within_episode_command_transitions"] for episode in episode_details
            ),
            "episodes_with_both_commands": sum(
                len(episode["gripper_close_command_counts"]) == 2 for episode in episode_details
            ),
            "episode_details": episode_details,
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _read_url(url: str, *, limit: int) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        if response.status != 200:
            raise ValueError(f"unexpected HTTP status {response.status}")
        payload = response.read(limit + 1)
    if len(payload) > limit:
        raise ValueError("pinned source response exceeds configured byte limit")
    return payload


def _resolve_url(path: str) -> str:
    return (
        f"https://huggingface.co/datasets/{REPO_ID}/resolve/{REVISION}/"
        f"{urllib.parse.quote(path, safe='/')}?download=true"
    )


def _parquet_paths(file_inventory: dict[str, Any], *, task: str) -> dict[int, tuple[str, int]]:
    if file_inventory.get("revision") != REVISION:
        raise ValueError("file inventory revision mismatch")
    prefix = f"pretrain/composite/{task}/"
    found: dict[int, tuple[str, int]] = {}

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            path = value.get("path", "")
            if (
                value.get("type") == "file"
                and path.startswith(prefix)
                and path.endswith(".parquet")
            ):
                match = re.search(r"/episode_(\d+)\.parquet$", path)
                size = value.get("size")
                if match is None or not isinstance(size, int) or size < 1:
                    raise ValueError("invalid PRETRAIN parquet path or size")
                index = int(match.group(1))
                if index in found:
                    raise ValueError("duplicate parquet path for episode index")
                found[index] = (path, size)
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(file_inventory)
    if not found:
        raise ValueError("no selected-task PRETRAIN parquet files in frozen inventory")
    return found


def _action_payload(path: Path, expected_episode: int) -> dict[str, Any]:
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    required = {
        "action",
        "observation.state",
        "timestamp",
        "frame_index",
        "episode_index",
        "task_index",
        "next.reward",
        "next.done",
    }
    missing = required - set(table.column_names)
    if missing:
        raise ValueError(f"parquet missing required columns: {sorted(missing)}")
    actions = table.column("action").to_pylist()
    states = table.column("observation.state").to_pylist()
    episode_ids = set(table.column("episode_index").to_pylist())
    if episode_ids != {expected_episode}:
        raise ValueError("parquet episode_index differs from frozen TRAIN manifest")
    if not actions or len(actions) != len(states):
        raise ValueError("action/state row count mismatch or empty episode")
    if any(row is None or len(row) != 12 for row in actions):
        raise ValueError("action rows must contain 12 values")
    if any(row is None or len(row) != 16 for row in states):
        raise ValueError("state rows must contain 16 values")
    action_array = np.asarray(actions, dtype=np.float64)
    state_array = np.asarray(states, dtype=np.float64)
    finite_action = np.isfinite(action_array)
    finite_state = np.isfinite(state_array)
    timestamps = table.column("timestamp").to_numpy(zero_copy_only=False)
    frame_indices = table.column("frame_index").to_numpy(zero_copy_only=False)
    done = table.column("next.done").to_numpy(zero_copy_only=False)
    rewards = table.column("next.reward").to_numpy(zero_copy_only=False)
    task_indices = set(table.column("task_index").to_pylist())
    return {
        "episode_index": expected_episode,
        "frames": int(table.num_rows),
        "action_rows": actions,
        "state_rows": states,
        "action_finite_count": int(finite_action.sum()),
        "action_value_count": int(action_array.size),
        "state_finite_count": int(finite_state.sum()),
        "state_value_count": int(state_array.size),
        "action_vectors_unique_rounded_1e-5": int(
            len({tuple(np.round(x, 5)) for x in action_array})
        ),
        "timestamp_strictly_increasing": bool(np.all(np.diff(timestamps) > 0)),
        "frame_index_strictly_increasing": bool(np.all(np.diff(frame_indices) > 0)),
        "done_count": int(np.count_nonzero(done)),
        "reward_nonzero_count": int(np.count_nonzero(rewards)),
        "reward_values": sorted(float(x) for x in np.unique(rewards)),
        "task_indices": sorted(int(x) for x in task_indices),
    }


def run_audit(
    *,
    group_result_path: Path,
    group_rows_paths: list[Path],
    file_inventory_path: Path,
    output_dir: Path,
    task: str = "DryDishes",
) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing attempt: {output_dir}")
    group_result = json.loads(group_result_path.read_text(encoding="utf-8"))
    if group_result.get("source", {}).get("revision") != REVISION:
        raise ValueError("combined group result revision mismatch")
    train_groups = set(group_result["split"]["train_groups"])
    validation_groups = set(group_result["split"]["validation_groups"])
    rows: list[dict[str, Any]] = []
    for rows_path in group_rows_paths:
        rows.extend(
            json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines() if line
        )
    candidate_groups = {row["group_id"] for row in rows}
    split = group_result["split"]
    if len(candidate_groups) != split["candidate_unique_groups"]:
        raise ValueError("candidate row group count differs from frozen combined result")
    excluded_count = split["candidate_unique_groups"] - split["fresh_unique_groups"]
    if len(candidate_groups - train_groups - validation_groups) != excluded_count:
        raise ValueError(
            "candidate groups outside train/validation differ from recorded exclusions"
        )
    train_rows = select_train_episode_rows(rows, train_groups, validation_groups, task=task)
    file_inventory = json.loads(file_inventory_path.read_text(encoding="utf-8"))
    available = _parquet_paths(file_inventory, task=task)
    output_dir.mkdir(parents=True)
    data_dir = output_dir / "train-parquet"
    data_dir.mkdir()

    version_prefixes = {row["source_path"].split("/lerobot/")[0] for row in train_rows}
    if len(version_prefixes) != 1:
        raise ValueError("selected task rows refer to multiple pinned data versions")
    version = next(iter(version_prefixes))
    info_path = f"{version}/lerobot/meta/info.json"
    modality_path = f"{version}/lerobot/meta/modality.json"
    tasks_path = f"{version}/lerobot/meta/tasks.jsonl"
    metadata: dict[str, bytes] = {}
    for name, relative_path in (
        ("info", info_path),
        ("modality", modality_path),
        ("tasks", tasks_path),
    ):
        metadata[name] = _read_url(_resolve_url(relative_path), limit=256 * 1024)
    info = json.loads(metadata["info"])
    modality = json.loads(metadata["modality"])
    task_rows = [
        json.loads(line) for line in metadata["tasks"].decode("utf-8").splitlines() if line.strip()
    ]

    episodes: list[dict[str, Any]] = []
    action_rows: list[list[float]] = []
    state_rows: list[list[float]] = []
    for row in train_rows:
        episode_index = row["episode_index"]
        if episode_index not in available:
            raise ValueError(f"TRAIN parquet missing from frozen file inventory: {episode_index}")
        source_path, expected_size = available[episode_index]
        if expected_size > MAX_PARQUET_BYTES:
            raise ValueError(f"TRAIN parquet exceeds {MAX_PARQUET_BYTES} byte cap")
        raw = _read_url(_resolve_url(source_path), limit=MAX_PARQUET_BYTES)
        if len(raw) != expected_size:
            raise ValueError(f"TRAIN parquet size mismatch: {episode_index}")
        local_path = data_dir / f"episode_{episode_index:06d}.parquet"
        local_path.write_bytes(raw)
        parsed = _action_payload(local_path, episode_index)
        parsed.update(
            {
                "group_id": row["group_id"],
                "parquet_path": source_path,
                "parquet_bytes": len(raw),
                "parquet_sha256": sha256_bytes(raw),
            }
        )
        episodes.append(parsed)
        action_rows.extend(parsed.pop("action_rows"))
        state_rows.extend(parsed.pop("state_rows"))

    if any(not episode["timestamp_strictly_increasing"] for episode in episodes):
        raise ValueError("TRAIN timestamps are not strictly increasing in every episode")
    if any(not episode["frame_index_strictly_increasing"] for episode in episodes):
        raise ValueError("TRAIN frame indices are not strictly increasing in every episode")

    task_by_index: dict[int, Any] = {}
    for row in task_rows:
        index = row.get("task_index", row.get("index"))
        if isinstance(index, int):
            task_by_index[index] = row
    selected_task_indices = sorted(
        {index for episode in episodes for index in episode["task_indices"]}
    )
    result = {
        "status": "TRAIN_ONLY_LABEL_SCHEMA_AND_SUPPORT_AUDIT_NOT_MODEL_QUALITY",
        "source": {"repo_id": REPO_ID, "revision": REVISION, "task": task, "version": version},
        "frozen_group_split": {
            "group_result_sha256": sha256_bytes(group_result_path.read_bytes()),
            "train_groups": len(train_groups),
            "validation_groups": len(validation_groups),
            "selected_task_train_groups": len({row["group_id"] for row in train_rows}),
            "selected_task_validation_groups": len(
                {
                    row["group_id"]
                    for row in rows
                    if row.get("task") == task and row.get("group_id") in validation_groups
                }
            ),
            "selected_task_excluded_episode_count": sum(
                row.get("task") == task
                and row.get("group_id") not in train_groups | validation_groups
                for row in rows
            ),
            "selected_task_train_episode_indices": [row["episode_index"] for row in train_rows],
            "validation_episode_payloads_read": False,
        },
        "scope": {
            "train_episodes_read": len(episodes),
            "frames_read": sum(episode["frames"] for episode in episodes),
            "parquet_payloads_read": True,
            "video_or_image_payloads_read": False,
            "sensor_state_values_read": True,
            "action_target_values_read": True,
            "validation_label_values_read": False,
            "model_fit_or_evaluation": False,
            "gpu_used": False,
        },
        "metadata": {
            "info_sha256": sha256_bytes(metadata["info"]),
            "modality_sha256": sha256_bytes(metadata["modality"]),
            "tasks_sha256": sha256_bytes(metadata["tasks"]),
            "info_total_episodes": info.get("total_episodes"),
            "info_fps": info.get("fps"),
            "features": info.get("features"),
            "modality_schema": modality,
            "task_index_rows": task_by_index,
            "selected_task_indices": selected_task_indices,
        },
        "train_action_summary": summarize_matrix(action_rows),
        "train_state_summary": summarize_matrix(state_rows),
        "train_event_summary": {
            "total_done_frames": sum(episode["done_count"] for episode in episodes),
            "total_nonzero_reward_frames": sum(
                episode["reward_nonzero_count"] for episode in episodes
            ),
            "episode_reward_values": sorted(
                {value for episode in episodes for value in episode["reward_values"]}
            ),
            "task_indices": selected_task_indices,
            "task_index_names": {
                str(index): task_by_index.get(index) for index in selected_task_indices
            },
            "rounded_unique_action_vectors": int(
                len({tuple(np.round(np.asarray(row, dtype=np.float64), 5)) for row in action_rows})
            ),
            "episode_lengths_min_median_max": [
                int(min(ep["frames"] for ep in episodes)),
                int(np.median([ep["frames"] for ep in episodes])),
                int(max(ep["frames"] for ep in episodes)),
            ],
        },
        "episode_receipts": episodes,
        "training_parquet_dir": str(data_dir),
        "training_parquet_total_bytes": sum(ep["parquet_bytes"] for ep in episodes),
    }
    (output_dir / "result.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group-result", type=Path, required=True)
    parser.add_argument("--group-rows", type=Path, nargs=2, required=True)
    parser.add_argument("--file-inventory", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--task", default="DryDishes")
    args = parser.parse_args()
    result = run_audit(
        group_result_path=args.group_result,
        group_rows_paths=args.group_rows,
        file_inventory_path=args.file_inventory,
        output_dir=args.output_dir,
        task=args.task,
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "train_episodes": result["scope"]["train_episodes_read"],
                "frames": result["scope"]["frames_read"],
                "action_rows": result["train_action_summary"]["rows"],
                "validation_payloads_read": result["frozen_group_split"][
                    "validation_episode_payloads_read"
                ],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
