"""Audit action/reward/done supervision on a frozen RoboCasa365 scene split."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import tarfile
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

DATASET_REVISION = "522e4ffa3bb9d9729f79b241c65fc9e589f2659c"
TASKS = {
    "ChooseRipeFruit",
    "GetToastedBread",
    "MultistepSteaming",
    "PortionOnSize",
    "SizeSorting",
}
TASK_AUDIT_HASHES = {
    "four_task_collection": "8fdcbd84d7315b6b119dc2bb17e93fa039373e4c5c0e4086437987774a8f4cd4",
    "get_toasted_bread": "c984261cd15de702a2ae488df3b0d42b583c1339cdf55106d36c72a65b16c2ac",
    "five_task_receipt": "46ecba65c3e90d4b3d490e4f10e50d22ebefb135ff5b1d15513c9de14e17e3cc",
}
SPLIT_AUDIT_SHA256 = "e058665a2f2065e82c48769d99cb5d7884ff4ba45fefcef86a6e7c6fac375722"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize_targets(
    *, actions: np.ndarray, rewards: np.ndarray, dones: np.ndarray
) -> dict[str, Any]:
    actions = np.asarray(actions, dtype=np.float64)
    rewards = np.asarray(rewards, dtype=np.float64).reshape(-1)
    dones = np.asarray(dones, dtype=bool).reshape(-1)
    if actions.ndim != 2 or not len(actions):
        raise ValueError("actions must be a nonempty rank-2 array")
    if len(actions) != len(rewards) or len(actions) != len(dones):
        raise ValueError("action/reward/done row counts differ")
    if not np.isfinite(actions).all() or not np.isfinite(rewards).all():
        raise ValueError("non-finite action or reward target")
    std = actions.std(axis=0)
    return {
        "frames": int(len(actions)),
        "action_dimensions": int(actions.shape[1]),
        "action_std_by_dimension": [float(v) for v in std],
        "nonconstant_action_dimensions": int(np.count_nonzero(std > 1e-8)),
        "action_abs_quantiles": {
            "p50": float(np.quantile(np.abs(actions), 0.50)),
            "p90": float(np.quantile(np.abs(actions), 0.90)),
            "p99": float(np.quantile(np.abs(actions), 0.99)),
            "max": float(np.max(np.abs(actions))),
        },
        "reward_nonzero_frames": int(np.count_nonzero(rewards)),
        "reward_nonzero_fraction": float(np.mean(rewards != 0)),
        "reward_values": {str(k): int(v) for k, v in sorted(Counter(rewards.tolist()).items())},
        "terminal_frames": int(dones.sum()),
        "terminal_fraction": float(dones.mean()),
    }


def _read_json_member(archive: tarfile.TarFile, name: str) -> dict[str, Any]:
    stream = archive.extractfile(name)
    if stream is None:
        raise ValueError(f"missing archive member {name}")
    return json.load(stream)


def audit_task_archive(
    *, task: str, archive_path: Path, expected_sha256: str,
    train_groups: set[str], validation_groups: set[str],
) -> dict[str, Any]:
    import pyarrow.parquet as pq

    observed_hash = sha256_file(archive_path)
    if observed_hash != expected_sha256:
        raise ValueError(f"{task} archive SHA-256 differs from pinned receipt")
    group_sets = {"train": train_groups, "validation": validation_groups}
    targets: dict[str, dict[str, list[np.ndarray]]] = {
        split: {key: [] for key in ("actions", "rewards", "dones")}
        for split in group_sets
    }
    states_by_split: dict[str, list[np.ndarray]] = {
        split: [] for split in group_sets
    }
    episode_counts = Counter()
    group_counts: dict[str, set[str]] = {split: set() for split in group_sets}
    reward_episode_counts = Counter()
    done_episode_counts = Counter()
    reward_group_counts: dict[str, set[str]] = {split: set() for split in group_sets}
    done_group_counts: dict[str, set[str]] = {split: set() for split in group_sets}
    episode_task_texts: dict[str, Counter[str]] = {
        split: Counter() for split in group_sets
    }
    description_support: dict[str, dict[str, dict[str, Any]]] = {
        split: {} for split in group_sets
    }
    with tarfile.open(archive_path, "r:") as archive:
        members = {member.name: member for member in archive.getmembers()}
        for name, member in members.items():
            if not name.startswith("lerobot/data/") or not name.endswith(".parquet"):
                continue
            episode = PurePosixPath(name).stem.removeprefix("episode_")
            metadata_name = f"lerobot/extras/episode_{episode}/ep_meta.json"
            metadata = _read_json_member(archive, metadata_name)
            group = f"{metadata['layout_id']}:{metadata['style_id']}"
            split = next((key for key, values in group_sets.items() if group in values), None)
            if split is None:
                continue
            source = archive.extractfile(member)
            if source is None:
                raise ValueError(f"cannot read parquet member {name}")
            table = pq.read_table(io.BytesIO(source.read()))
            required = {
                "annotation.human.task_description", "observation.state", "action",
                "next.reward", "next.done",
            }
            missing = required - set(table.column_names)
            if missing:
                raise ValueError(f"{name} missing target columns: {sorted(missing)}")
            action_column = table["action"].combine_chunks()
            action_values = np.asarray(
                action_column.values.to_numpy(zero_copy_only=False), dtype=np.float64
            ).reshape(table.num_rows, -1)
            reward_values = np.asarray(
                table["next.reward"].combine_chunks().to_numpy(zero_copy_only=False),
                dtype=np.float64,
            )
            done_values = np.asarray(
                table["next.done"].combine_chunks().to_pylist(), dtype=bool
            )
            state_column = table["observation.state"].combine_chunks()
            states = np.asarray(
                state_column.values.to_numpy(zero_copy_only=False), dtype=np.float64
            ).reshape(table.num_rows, -1)
            if not np.isfinite(states).all():
                raise ValueError(f"{name} contains non-finite observation.state values")
            states_by_split[split].append(states)
            targets[split]["actions"].append(action_values)
            targets[split]["rewards"].append(reward_values)
            targets[split]["dones"].append(done_values)
            episode_counts[split] += 1
            group_counts[split].add(group)
            description_ids = table["annotation.human.task_description"].to_pylist()
            episode_task_texts[split].update(map(str, description_ids))
            if np.any(reward_values != 0):
                reward_episode_counts[split] += 1
                reward_group_counts[split].add(group)
            if np.any(done_values):
                done_episode_counts[split] += 1
                done_group_counts[split].add(group)
            for description_id in set(map(str, description_ids)):
                support = description_support[split].setdefault(
                    description_id, {"episodes": 0, "scene_groups": set()}
                )
                support["episodes"] += 1
                support["scene_groups"].add(group)

    results: dict[str, Any] = {}
    for split in group_sets:
        if not targets[split]["actions"]:
            raise ValueError(f"{task}/{split} contains no selected episodes")
        merged = {
            key: np.concatenate(values, axis=0)
            for key, values in targets[split].items()
        }
        result = summarize_targets(**merged)
        state_values = np.concatenate(states_by_split[split], axis=0)
        state_std = state_values.std(axis=0)
        result.update(
            {
                "observation_state_dimensions": int(state_values.shape[1]),
                "nonconstant_observation_state_dimensions": int(
                    np.count_nonzero(state_std > 1e-8)
                ),
                "episodes": episode_counts[split],
                "scene_groups": len(group_counts[split]),
                "task_description_id_frames": dict(episode_task_texts[split]),
                "task_description_id_support": {
                    key: {
                        "episodes": value["episodes"],
                        "scene_groups": len(value["scene_groups"]),
                    }
                    for key, value in sorted(description_support[split].items())
                },
                "episodes_with_nonzero_reward": reward_episode_counts[split],
                "scene_groups_with_nonzero_reward": len(reward_group_counts[split]),
                "episodes_with_terminal_done": done_episode_counts[split],
                "scene_groups_with_terminal_done": len(done_group_counts[split]),
            }
        )
        results[split] = result
    return {"task": task, "archive_sha256": observed_hash, "splits": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--four-task-audit", type=Path, required=True)
    parser.add_argument("--toast-audit", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--split-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {args.output}")
    input_paths = {
        "four_task_collection": args.four_task_audit,
        "get_toasted_bread": args.toast_audit,
        "five_task_receipt": args.receipt,
    }
    input_hashes = {key: sha256_file(path) for key, path in input_paths.items()}
    if input_hashes != TASK_AUDIT_HASHES:
        raise ValueError("pinned audit or receipt input hash mismatch")
    four = json.loads(args.four_task_audit.read_text(encoding="utf-8"))
    toast = json.loads(args.toast_audit.read_text(encoding="utf-8"))
    receipt_rows = json.loads(args.receipt.read_text(encoding="utf-8"))
    receipt = {row["task"]: row for row in receipt_rows}
    split_audit = json.loads(args.split_audit.read_text(encoding="utf-8"))
    split_audit_hash = sha256_file(args.split_audit)
    if split_audit_hash != SPLIT_AUDIT_SHA256:
        raise ValueError("split audit hash differs from the frozen manifest")
    split = split_audit.get("group_split", {})
    if split.get("dataset_revision") != DATASET_REVISION or split.get("seed") != 17:
        raise ValueError("split audit does not match the frozen revision and seed")
    train_groups = set(split.get("train_scene_groups", []))
    validation_groups = set(split.get("validation_scene_groups", []))
    if not train_groups or not validation_groups or train_groups & validation_groups:
        raise ValueError("frozen split group assignments are empty or overlap")
    audits = dict(four["task_audits"])
    audits["GetToastedBread"] = toast
    results = []
    for task in sorted(TASKS):
        row = receipt[task]
        results.append(
            audit_task_archive(
                task=task,
                archive_path=Path(row["local_path"]),
                expected_sha256=row["sha256"],
                train_groups=train_groups,
                validation_groups=validation_groups,
            )
        )
    payload = {
        "schema_version": 1,
        "status": "RAW_PARQUET_TARGET_SUPPORT_AUDIT",
        "dataset_revision": DATASET_REVISION,
        "input_hashes": input_hashes,
        "split_audit_sha256": split_audit_hash,
        "seed": 17,
        "group_counts": {
            "train": len(train_groups), "validation": len(validation_groups),
            "overlap": len(train_groups & validation_groups),
        },
        "tasks": results,
        "interpretation_limits": [
            "Frame-level counts are correlated and are not independent sample counts.",
            "This is target coverage, not a learned-model evaluation.",
            "Sparse reward and done labels do not substitute for task success labels.",
            "Task-description integer IDs are summarized but not interpreted as quality labels.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = {
        "status": payload["status"],
        "group_counts": payload["group_counts"],
        "tasks": results,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
