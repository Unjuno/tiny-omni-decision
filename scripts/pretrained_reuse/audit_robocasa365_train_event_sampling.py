"""Compare uniform and event-covering action sampling on TRAIN episodes only."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path
from typing import Any

import numpy as np

from scripts.pretrained_reuse.extract_robocasa365_frozen_action_features import query_frames

EVENTS = ("base_motion_active", "control_mode_transition", "gripper_close_transition")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _event_matrix(actions: np.ndarray) -> np.ndarray:
    values = np.asarray(actions, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 12 or not np.isfinite(values).all():
        raise ValueError("actions must be a finite [N,12] array")
    events = np.zeros((len(values), len(EVENTS)), dtype=bool)
    events[:, 0] = np.any(np.abs(values[:, 0:4]) > 1e-6, axis=1)
    events[1:, 1] = values[1:, 4] != values[:-1, 4]
    events[1:, 2] = values[1:, 11] != values[:-1, 11]
    return events


def _greedy_event_queries(actions: np.ndarray, baseline: tuple[int, ...]) -> tuple[int, ...]:
    """Choose three query frames by event coverage, then fill temporal gaps."""
    valid_queries = np.arange(20, len(actions) - 20, dtype=np.int64)
    target_indices = valid_queries + 20
    events = _event_matrix(actions)[target_indices]
    selected: list[int] = []
    covered = np.zeros(len(EVENTS), dtype=bool)
    while len(selected) < min(3, len(valid_queries)):
        best_index = None
        best_gain = 0
        for index in range(len(target_indices)):
            query = int(valid_queries[index])
            if query in selected:
                continue
            gain = int(np.sum(events[index] & ~covered))
            if gain > best_gain:
                best_gain = gain
                best_index = index
        if best_index is None:
            break
        query = int(valid_queries[best_index])
        selected.append(query)
        covered |= events[best_index]
    for query in baseline:
        if len(selected) >= 3:
            break
        if query not in selected:
            selected.append(query)
    for candidate in np.rint(np.linspace(valid_queries[0], valid_queries[-1], 3)).astype(int):
        if len(selected) >= 3:
            break
        if int(candidate) not in selected:
            selected.append(int(candidate))
    return tuple(sorted(selected))


def _policy_metrics(rows: list[dict[str, Any]], policy: str) -> dict[str, Any]:
    per_task: dict[str, Any] = {}
    for task in sorted({row["task"] for row in rows}):
        task_rows = [row for row in rows if row["task"] == task]
        source_eligible = {event: 0 for event in EVENTS}
        episodes_covered = {event: 0 for event in EVENTS}
        selected_positive = {event: 0 for event in EVENTS}
        selected_targets: list[np.ndarray] = []
        episode_count = 0
        for row in task_rows:
            actions = row["actions"]
            queries = row[policy]
            targets = np.asarray(queries, dtype=np.int64) + 20
            full_events = _event_matrix(actions)
            valid_targets = np.arange(40, len(actions), dtype=np.int64)
            for event_index, event in enumerate(EVENTS):
                eligible = bool(full_events[valid_targets, event_index].any())
                covered = bool(full_events[targets, event_index].any())
                source_eligible[event] += int(eligible)
                episodes_covered[event] += int(covered and eligible)
                selected_positive[event] += int(full_events[targets, event_index].sum())
            selected_targets.extend(actions[targets])
            episode_count += 1
        per_task[task] = {
            "episodes": episode_count,
            "selected_queries": len(selected_targets),
            "eligible_episodes_by_event": source_eligible,
            "eligible_episodes_with_event_covered": episodes_covered,
            "selected_event_target_count": selected_positive,
            "selected_event_episode_recall": {
                event: (
                    episodes_covered[event] / source_eligible[event]
                    if source_eligible[event]
                    else None
                )
                for event in EVENTS
            },
            "unique_action_vectors_rounded_1e-5": int(
                len(np.unique(np.round(np.asarray(selected_targets), 5), axis=0))
            ),
        }
    return {"per_task": per_task}


def audit_train_event_sampling(
    feature_path: Path, feature_metadata_path: Path, archive_receipt_path: Path
) -> dict[str, Any]:
    import pyarrow.parquet as pq

    metadata = json.loads(feature_metadata_path.read_text(encoding="utf-8"))
    if _sha256(feature_path) != metadata.get("feature_file_sha256"):
        raise ValueError("feature archive SHA-256 does not match metadata")
    if metadata.get("status") != "PASS_FROZEN_VIDEO_STATE_ACTION_FEATURE_EXTRACTION":
        raise ValueError("unexpected feature metadata status")
    receipt = json.loads(archive_receipt_path.read_text(encoding="utf-8"))
    by_task = {row["task"]: row for row in receipt}
    with np.load(feature_path, allow_pickle=False) as features:
        tasks = list(metadata["samples_by_task"]["train"])
        task_index = {task: index for index, task in enumerate(tasks)}
        expected: dict[tuple[str, str], dict[str, Any]] = {}
        sample_ids = features["train_sample_ids"].astype(str)
        indices = features["train_task_indices"]
        cached_targets = features["train_actions"]
        for row, sample_id in enumerate(sample_ids):
            task, group, episode_token, query_token = sample_id.split("/")
            episode = int(episode_token.removeprefix("episode_"))
            query = int(query_token.removeprefix("q_"))
            if indices[row] != task_index[task]:
                raise ValueError(f"task index mismatch: {sample_id}")
            key = (task, f"{episode:06d}")
            entry = expected.setdefault(key, {"group": group, "baseline": {}, "cached": {}})
            if entry["group"] != group:
                raise ValueError(f"train episode maps to multiple groups: {key}")
            target = query + 20
            entry["baseline"][query] = None
            entry["cached"][target] = cached_targets[row]

        episodes: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for task in tasks:
            archive_row = by_task.get(task)
            if archive_row is None:
                raise ValueError(f"missing archive receipt: {task}")
            archive_path = Path(archive_row["local_path"])
            if archive_path.stat().st_size != int(archive_row["bytes"]):
                raise ValueError(f"archive byte size mismatch: {task}")
            if _sha256(archive_path) != archive_row["sha256"]:
                raise ValueError(f"archive SHA-256 mismatch: {task}")
            with tarfile.open(archive_path, "r:") as archive:
                members = {
                    member.name: member
                    for member in archive.getmembers()
                    if member.isfile()
                }
                for (candidate_task, episode), expected_episode in expected.items():
                    if candidate_task != task:
                        continue
                    number = int(episode)
                    meta_name = f"lerobot/extras/episode_{number:06d}/ep_meta.json"
                    parquet_name = f"lerobot/data/chunk-000/episode_{number:06d}.parquet"
                    if meta_name not in members or parquet_name not in members:
                        raise ValueError(f"missing TRAIN episode members: {task}/{episode}")
                    meta_stream = archive.extractfile(members[meta_name])
                    source_meta = json.load(meta_stream)
                    group = f"{source_meta['layout_id']}:{source_meta['style_id']}"
                    if group != expected_episode["group"]:
                        raise ValueError(f"TRAIN group mismatch: {task}/{episode}")
                    data_stream = archive.extractfile(members[parquet_name])
                    table = pq.read_table(io.BytesIO(data_stream.read()), columns=["action"])
                    actions = np.asarray(
                        table["action"].combine_chunks().values.to_numpy(zero_copy_only=False),
                        dtype=np.float32,
                    ).reshape(table.num_rows, 12)
                    if not np.isfinite(actions).all():
                        raise ValueError(f"non-finite TRAIN action: {task}/{episode}")
                    cached = expected_episode["cached"]
                    cached_indices = sorted(cached)
                    source_at_cached_targets = actions[cached_indices]
                    cached_values = np.stack([cached[i] for i in cached_indices])
                    if not np.array_equal(source_at_cached_targets, cached_values):
                        raise ValueError(
                            f"cached TRAIN labels differ from source: {task}/{episode}"
                        )
                    baseline = tuple(sorted(expected_episode["baseline"]))
                    if len(baseline) != 3 or baseline != query_frames(len(actions)):
                        raise ValueError(f"unexpected current TRAIN query policy: {task}/{episode}")
                    event_aware = _greedy_event_queries(actions, baseline)
                    if len(event_aware) != 3 or any(
                        q < 20 or q + 20 >= len(actions) for q in event_aware
                    ):
                        raise ValueError(f"invalid event-aware query positions: {task}/{episode}")
                    episodes.append(
                        {
                            "task": task,
                            "group": group,
                            "episode": episode,
                            "actions": actions,
                            "uniform": baseline,
                            "event_aware": event_aware,
                        }
                    )
                    seen.add((task, episode))
        expected_keys = {(task, episode) for task, episode in expected}
        if seen != expected_keys:
            raise ValueError("not all cached TRAIN episodes were reconciled")
        return {
            "status": "PASS_TRAIN_ONLY_ACTION_EVENT_SAMPLING_AUDIT",
            "feature_file_sha256": metadata["feature_file_sha256"],
            "feature_metadata_sha256": _sha256(feature_metadata_path),
            "archive_receipt_sha256": _sha256(archive_receipt_path),
            "scope": {
                "train_cache_sample_ids_read": len(sample_ids),
                "train_episodes_reconciled": len(episodes),
                "validation_arrays_read": False,
                "validation_labels_used": False,
                "videos_decoded": False,
                "model_fit": False,
                "sealed_or_target_split_read": False,
            },
            "event_definitions": {
                "base_motion_active": "any abs(action[0:4]) > 1e-6 at target frame",
                "control_mode_transition": "action[4] differs from previous frame",
                "gripper_close_transition": "action[11] differs from previous frame",
            },
            "policies": {
                "uniform": _policy_metrics(episodes, "uniform"),
                "event_aware": _policy_metrics(episodes, "event_aware"),
            },
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--feature-metadata", type=Path, required=True)
    parser.add_argument("--archive-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite output: {args.output}")
    result = audit_train_event_sampling(args.features, args.feature_metadata, args.archive_receipt)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], **result["scope"]}))


if __name__ == "__main__":
    main()
