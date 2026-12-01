"""Audit whether a fixed end-effector-Y action-choice label transfers across RoboCasa tasks."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from scripts.pretrained_reuse.audit_robocasa_temporal_horizon_support import train_rows_and_indices

EXPECTED_SPLIT_HASH = "49335e3cd50a7a4fb24e525099e702f9e9e91934ce66bf1933ce5698ea27302d"
EXPECTED_CONFIG_SHA256 = "7439580ea9f2d8d5f5eb00775538fcb936138f6160bfb7bfb81c12175c5854af"
EXPECTED_RECORDS_SHA256 = "ab2f026862794c229b83d2d9459e20be27a1fdfaa0cb801db13838b80d67330a"
EXPECTED_TARGETS_SHA256 = "8d9398d73c170869096b82cc56e3ac9b170fe8f58f76a4e6d23bcf9082334f9f"
Y_AXIS_ACTION_DIMENSION = 6
OPTION_NAMES = ("negative_y", "neutral_y", "positive_y")
ACTION_GROUPS = (
    "base_motion",
    "base_motion",
    "base_motion",
    "base_motion",
    "control_mode",
    "end_effector_position",
    "end_effector_position",
    "end_effector_position",
    "end_effector_rotation",
    "end_effector_rotation",
    "end_effector_rotation",
    "gripper_close",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize_action_options(
    rows: list[dict[str, Any]], action_targets: np.ndarray, *, deadband: float = 0.05
) -> dict[str, Any]:
    actions = np.asarray(action_targets, dtype=np.float64)
    if actions.shape != (len(rows), 12) or not np.isfinite(actions).all():
        raise ValueError("train action targets must be a finite [rows,12] matrix")
    if not np.isfinite(deadband) or deadband <= 0:
        raise ValueError("deadband must be positive and finite")

    y_values = actions[:, Y_AXIS_ACTION_DIMENSION]
    labels = np.ones(len(rows), dtype=np.int64)
    labels[y_values < -deadband - 1e-7] = 0
    labels[y_values > deadband + 1e-7] = 2
    task_rows: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        if row.get("split") != "train":
            raise ValueError("only train rows are allowed")
        task_rows.setdefault(str(row["task"]), []).append(index)

    per_task = {}
    for task, indices in sorted(task_rows.items()):
        selected = labels[indices]
        counts = Counter(int(label) for label in selected)
        dimension_activity = np.mean(np.abs(actions[indices]) > 1e-7, axis=0)
        per_task[task] = {
            "sample_count": len(indices),
            "unique_episodes": len({int(rows[index]["episode_index"]) for index in indices}),
            "unique_scene_groups": len({str(rows[index]["scene_group"]) for index in indices}),
            "option_counts": {
                name: int(counts.get(option_index, 0))
                for option_index, name in enumerate(OPTION_NAMES)
            },
            "majority_option_accuracy": float(max(counts.values()) / len(indices)),
            "neutral_fraction": float(np.mean(selected == 1)),
            "y_dimension_group": ACTION_GROUPS[Y_AXIS_ACTION_DIMENSION],
            "y_dimension_zero_fraction": float(
                np.mean(np.abs(actions[indices, Y_AXIS_ACTION_DIMENSION]) <= 1e-7)
            ),
            "active_action_dimension_fraction": dimension_activity.tolist(),
        }

    all_counts = Counter(int(label) for label in labels)
    return {
        "sample_count": len(rows),
        "unique_episodes": len({(str(row["task"]), int(row["episode_index"])) for row in rows}),
        "unique_scene_groups": len({str(row["scene_group"]) for row in rows}),
        "fixed_option_definition": {
            "dimension": Y_AXIS_ACTION_DIMENSION,
            "source_action_group": ACTION_GROUPS[Y_AXIS_ACTION_DIMENSION],
            "deadband": deadband,
            "option_order": list(OPTION_NAMES),
        },
        "pooled_option_counts": {
            name: int(all_counts.get(option_index, 0))
            for option_index, name in enumerate(OPTION_NAMES)
        },
        "pooled_majority_option_accuracy": float(max(all_counts.values()) / len(rows)),
        "macro_task_majority_option_accuracy": float(
            np.mean([summary["majority_option_accuracy"] for summary in per_task.values()])
        ),
        "per_task": per_task,
    }


def audit(samples_dir: Path) -> dict[str, Any]:
    config_path = samples_dir / "config.json"
    records_path = samples_dir / "records.jsonl"
    targets_path = samples_dir / "targets-and-inputs.npz"
    hashes = {
        "config_sha256": sha256_file(config_path),
        "records_sha256": sha256_file(records_path),
        "targets_sha256": sha256_file(targets_path),
    }
    expected = {
        "config_sha256": EXPECTED_CONFIG_SHA256,
        "records_sha256": EXPECTED_RECORDS_SHA256,
        "targets_sha256": EXPECTED_TARGETS_SHA256,
    }
    if hashes != expected:
        raise ValueError("frozen RoboCasa sample input hash mismatch")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("split_hash") != EXPECTED_SPLIT_HASH:
        raise ValueError("unexpected scene split")

    rows, train_indices = train_rows_and_indices(records_path)
    if len(rows) != int(config["train_samples"]):
        raise ValueError("train record count differs from frozen config")
    with np.load(targets_path, allow_pickle=False) as targets:
        all_actions = targets["action_targets"]
        if all_actions.shape != (int(config["samples"]), 12):
            raise ValueError("action target array shape differs from frozen config")
        train_actions = all_actions[np.asarray(train_indices, dtype=np.int64)]
    return {
        "schema_version": 1,
        "scope": "frozen RoboCasa TRAIN action rows only; label-semantic audit, no model fit",
        "source_revision": "robocasa/robocasa@e1e5355827e76b937255d252d053017e9a225bbd",
        "split_hash": EXPECTED_SPLIT_HASH,
        "input_hashes": hashes,
        "validation_rows_in_npz_container": True,
        "validation_values_used_in_summary": False,
        "sealed_audit_accessed": False,
        "model_fit_or_gpu_used": False,
        "result": summarize_action_options(rows, train_actions),
        "generated_utc": datetime.now(UTC).isoformat(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = audit(args.samples)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result["result"], sort_keys=True))


if __name__ == "__main__":
    main()
