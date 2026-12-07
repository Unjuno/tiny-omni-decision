"""Compare sampled RoboCasa action targets with full selected-episode action streams."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import tarfile
from pathlib import Path
from typing import Any

import numpy as np


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _profile(actions: np.ndarray) -> dict[str, Any]:
    values = np.asarray(actions, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 12 or not np.isfinite(values).all():
        raise ValueError("actions must be a finite [N,12] array")
    nonzero = np.abs(values) > 1e-6
    mode, mode_counts = np.unique(values[:, 4], return_counts=True)
    gripper, gripper_counts = np.unique(values[:, 11], return_counts=True)
    return {
        "rows": int(len(values)),
        "std_by_coordinate": values.std(axis=0).tolist(),
        "constant_coordinates": np.flatnonzero(values.std(axis=0) <= 1e-8).astype(int).tolist(),
        "active_row_fraction": {
            "base_motion_0_3": float(np.any(nonzero[:, 0:4], axis=1).mean()),
            "end_effector_position_5_7": float(np.any(nonzero[:, 5:8], axis=1).mean()),
            "end_effector_rotation_8_10": float(np.any(nonzero[:, 8:11], axis=1).mean()),
        },
        "control_mode_counts": {
            str(float(k)): int(v) for k, v in zip(mode, mode_counts, strict=True)
        },
        "gripper_close_counts": {
            str(float(k)): int(v) for k, v in zip(gripper, gripper_counts, strict=True)
        },
    }


def audit_query_coverage(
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
    expected_tasks = list(metadata["samples_by_task"]["train"])
    if set(by_task) != set(expected_tasks):
        raise ValueError("archive receipt tasks differ from the feature cache")

    with np.load(feature_path, allow_pickle=False) as features:
        expectations: dict[tuple[str, str], dict[str, Any]] = {}
        split_rows: dict[str, dict[str, list[np.ndarray]]] = {
            split: {task: [] for task in expected_tasks} for split in ("train", "validation")
        }
        task_to_index = {task: index for index, task in enumerate(expected_tasks)}
        for split in ("train", "validation"):
            sample_ids = features[f"{split}_sample_ids"].astype(str)
            task_indices = features[f"{split}_task_indices"]
            target_actions = features[f"{split}_actions"]
            for row, sample_id in enumerate(sample_ids):
                task, group, episode_token, query_token = sample_id.split("/")
                episode_match = re.fullmatch(r"episode_(\d+)", episode_token)
                query_match = re.fullmatch(r"q_(\d+)", query_token)
                if not episode_match or not query_match:
                    raise ValueError(f"malformed sample ID: {sample_id}")
                if task_indices[row] != task_to_index[task]:
                    raise ValueError(f"task ID mismatch in sample: {sample_id}")
                key = (task, f"{int(episode_match.group(1)):06d}")
                entry = expectations.setdefault(
                    key, {"split": split, "group": group, "targets": {}}
                )
                if entry["split"] != split or entry["group"] != group:
                    raise ValueError(f"episode identity crosses groups or splits: {key}")
                query = int(query_match.group(1))
                target_index = query + int(metadata["horizon_frames"])
                if target_index in entry["targets"]:
                    raise ValueError(f"duplicate target frame in cache: {sample_id}")
                entry["targets"][target_index] = target_actions[row]

        seen: set[tuple[str, str]] = set()
        schema_hashes: dict[str, str] = {}
        for task, archive_row in by_task.items():
            path = Path(archive_row["local_path"])
            if path.stat().st_size != int(archive_row["bytes"]):
                raise ValueError(f"archive byte size mismatch: {task}")
            if _sha256(path) != archive_row["sha256"]:
                raise ValueError(f"archive SHA-256 mismatch: {task}")
            with tarfile.open(path, "r:") as archive:
                members = {
                    member.name: member
                    for member in archive.getmembers()
                    if member.isfile()
                }
                schema_stream = archive.extractfile("lerobot/meta/modality.json")
                if schema_stream is None:
                    raise ValueError(f"missing modality.json: {task}")
                schema_bytes = schema_stream.read()
                schema_hashes[task] = hashlib.sha256(schema_bytes).hexdigest()
                schema = json.loads(schema_bytes)
                expected_action_schema = {
                    "base_motion": {"start": 0, "end": 4},
                    "control_mode": {"start": 4, "end": 5},
                    "end_effector_position": {"start": 5, "end": 8},
                    "end_effector_rotation": {"start": 8, "end": 11},
                    "gripper_close": {"start": 11, "end": 12},
                }
                actual_schema = {
                    name: {"start": int(span["start"]), "end": int(span["end"])}
                    for name, span in schema["action"].items()
                }
                if actual_schema != expected_action_schema:
                    raise ValueError(f"unexpected action schema: {task}")
                parquet_members = sorted(
                    member for member in members if re.search(r"episode_\d+\.parquet$", member)
                )
                for parquet_name in parquet_members:
                    number = re.search(r"episode_(\d+)\.parquet$", parquet_name).group(1)
                    key = (task, f"{int(number):06d}")
                    expected = expectations.get(key)
                    if expected is None:
                        continue
                    metadata_name = f"lerobot/extras/episode_{int(number):06d}/ep_meta.json"
                    metadata_member = members.get(metadata_name)
                    if metadata_member is None:
                        raise ValueError(f"missing episode metadata: {task}/{number}")
                    metadata_stream = archive.extractfile(metadata_member)
                    episode_metadata = json.load(metadata_stream)
                    group = f"{episode_metadata['layout_id']}:{episode_metadata['style_id']}"
                    if group != expected["group"]:
                        raise ValueError(f"scene group mismatch: {task}/{number}")
                    parquet_stream = archive.extractfile(members[parquet_name])
                    table = pq.read_table(io.BytesIO(parquet_stream.read()), columns=["action"])
                    actions = np.asarray(
                        table["action"].combine_chunks().values.to_numpy(zero_copy_only=False),
                        dtype=np.float32,
                    ).reshape(table.num_rows, 12)
                    target_indices = sorted(expected["targets"])
                    if target_indices[-1] >= len(actions):
                        raise ValueError(f"target index outside episode: {task}/{number}")
                    sampled = actions[target_indices]
                    cached = np.stack([expected["targets"][index] for index in target_indices])
                    if not np.array_equal(sampled, cached):
                        raise ValueError(
                            f"cached targets differ from source parquet: {task}/{number}"
                        )
                    split_rows[expected["split"]][task].append((actions, sampled))
                    seen.add(key)
        if seen != set(expectations):
            missing = sorted(set(expectations) - seen)
            raise ValueError(f"feature cache episodes absent from source archives: {missing[:5]}")

        output: dict[str, Any] = {
            "status": "PASS_ROBOCASA365_QUERY_ACTION_SOURCE_RECONCILIATION",
            "feature_file_sha256": metadata["feature_file_sha256"],
            "feature_metadata_sha256": _sha256(feature_metadata_path),
            "archive_receipt_sha256": _sha256(archive_receipt_path),
            "action_schema": expected_action_schema,
            "modality_json_sha256_by_task": schema_hashes,
            "reconciled_selected_episodes": len(seen),
            "splits": {},
        }
        for split, tasks in split_rows.items():
            output["splits"][split] = {}
            for task, episode_rows in tasks.items():
                if not episode_rows:
                    raise ValueError(f"no selected episodes for {split}/{task}")
                all_frames = np.concatenate([pair[0] for pair in episode_rows])
                query_targets = np.concatenate([pair[1] for pair in episode_rows])
                output["splits"][split][task] = {
                    "episodes": len(episode_rows),
                    "full_action_frames": _profile(all_frames),
                    "sampled_query_targets": _profile(query_targets),
                    "query_rows_as_fraction_of_selected_episode_frames": float(
                        len(query_targets) / len(all_frames)
                    ),
                }
        return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--feature-metadata", type=Path, required=True)
    parser.add_argument("--archive-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite output: {args.output}")
    result = audit_query_coverage(args.features, args.feature_metadata, args.archive_receipt)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {"status": result["status"], "episodes": result["reconciled_selected_episodes"]}
        )
    )


if __name__ == "__main__":
    main()
