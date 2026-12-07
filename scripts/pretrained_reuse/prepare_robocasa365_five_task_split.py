"""Build a deterministic scene-group split from pinned RoboCasa TRAIN audits."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

FOUR_TASK_AUDIT_SHA256 = "8fdcbd84d7315b6b119dc2bb17e93fa039373e4c5c0e4086437987774a8f4cd4"
TOAST_AUDIT_SHA256 = "c984261cd15de702a2ae488df3b0d42b583c1339cdf55106d36c72a65b16c2ac"
RECEIPT_SHA256 = "46ecba65c3e90d4b3d490e4f10e50d22ebefb135ff5b1d15513c9de14e17e3cc"
DATASET_REVISION = "522e4ffa3bb9d9729f79b241c65fc9e589f2659c"
TASKS = {
    "ChooseRipeFruit",
    "MultistepSteaming",
    "PortionOnSize",
    "SizeSorting",
    "GetToastedBread",
}


def _read_pinned(path: Path, expected_sha256: str) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"pinned input hash mismatch: {path}")
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value, digest


def _prior_inventory(report: dict[str, Any]) -> set[tuple[str, int, int, int]]:
    rows = report.get("prior_archives_scanned")
    if not isinstance(rows, list):
        raise ValueError("missing prior archive inventory")
    inventory = {
        (
            row["archive"],
            int(row["archive_bytes"]),
            int(row["episode_metadata_count"]),
            int(row["video_file_count"]),
        )
        for row in rows
    }
    if len(inventory) != 14:
        raise ValueError("expected the same 14 previously audited local archives")
    return inventory


def _prior_group_ids(value: Any) -> set[str]:
    if isinstance(value, dict):
        return set(value)
    if isinstance(value, list):
        return set(value)
    raise ValueError("invalid prior scene-group overlap field")


def _archive_receipt(receipt_path: Path) -> tuple[dict[str, dict[str, Any]], str]:
    raw = receipt_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != RECEIPT_SHA256:
        raise ValueError("pinned five-task archive receipt hash mismatch")
    rows = json.loads(raw)
    if not isinstance(rows, list):
        raise ValueError("archive receipt must be a list")
    receipt = {row["task"]: row for row in rows}
    if len(receipt) != len(rows) or set(receipt) != TASKS:
        raise ValueError("receipt task set differs from the five frozen tasks")
    if any(row.get("revision") != DATASET_REVISION for row in rows):
        raise ValueError("receipt mixes dataset revisions")
    return receipt, digest


def build_split(
    four_audit: dict[str, Any],
    toast_audit: dict[str, Any],
    receipt: dict[str, dict[str, Any]],
    *,
    seed: int = 17,
    validation_fraction: float = 0.20,
) -> dict[str, Any]:
    if four_audit.get("expected_revision") != DATASET_REVISION:
        raise ValueError("four-task audit revision mismatch")
    if toast_audit.get("source_archive_sha256") != receipt["GetToastedBread"]["sha256"]:
        raise ValueError("GetToastedBread audit does not match its receipt")

    audits = dict(four_audit.get("task_audits", {}))
    if set(audits) != TASKS - {"GetToastedBread"}:
        raise ValueError("four-task audit task set mismatch")
    audits["GetToastedBread"] = toast_audit

    inventory = _prior_inventory(next(iter(audits.values())))
    for task, audit in audits.items():
        if _prior_inventory(audit) != inventory:
            raise ValueError("candidate audits use different prior archive inventories")
        source = four_audit.get("sources", {}).get(task)
        if task == "GetToastedBread":
            source = {
                "sha256": toast_audit.get("source_archive_sha256"),
                "bytes": toast_audit.get("archive_bytes"),
                "source_path": toast_audit.get("source_path"),
            }
        row = receipt[task]
        if not source:
            raise ValueError(f"{task} is missing from the audit source receipt")
        if row.get("revision") != DATASET_REVISION:
            raise ValueError(f"{task} receipt revision mismatch")
        if source.get("revision", DATASET_REVISION) != DATASET_REVISION:
            raise ValueError(f"{task} audit revision mismatch")
        if source.get("sha256") != row.get("sha256"):
            raise ValueError(f"{task} audit archive hash does not match receipt")
        if task != "GetToastedBread" and int(source.get("bytes", -1)) != int(
            row.get("bytes", -2)
        ):
            raise ValueError(f"{task} audit archive size does not match receipt")

    prior_groups: set[str] = set()
    groups_by_task: dict[str, set[str]] = {}
    episodes_by_group: dict[str, dict[str, int]] = {}
    videos_by_task: dict[str, set[str]] = {}
    for task, audit in audits.items():
        counts = audit.get("scene_group_episode_counts")
        videos = audit.get("video_sha256s")
        if not isinstance(counts, dict) or not counts or not isinstance(videos, list):
            raise ValueError(f"{task} is missing scene groups or media hashes")
        prior = _prior_group_ids(audit.get("scene_group_overlap_with_prior"))
        if not prior <= set(counts):
            raise ValueError(f"{task} has invalid prior-group overlap")
        prior_groups.update(prior)
        groups_by_task[task] = set(counts)
        episodes_by_group[task] = {group: int(n) for group, n in counts.items()}
        if int(audit.get("internal_duplicate_video_hash_count", 0)) != 0:
            raise ValueError(f"{task} contains internal duplicate video assets")
        videos_by_task[task] = set(videos)

    all_videos: set[str] = set()
    for task in TASKS:
        overlap = all_videos & videos_by_task[task]
        if overlap:
            raise ValueError(f"exact video identity overlaps candidate task {task}")
        all_videos.update(videos_by_task[task])

    fresh_by_task = {task: groups - prior_groups for task, groups in groups_by_task.items()}
    all_fresh = set().union(*fresh_by_task.values())
    ordered = sorted(
        all_fresh,
        key=lambda group: hashlib.sha256(f"{seed}:{group}".encode()).hexdigest(),
    )
    validation_count = math.ceil(len(ordered) * validation_fraction)
    validation = set(ordered[:validation_count])
    train = set(ordered[validation_count:])
    if train & validation or train | validation != all_fresh:
        raise ValueError("scene-group split is incomplete or overlapping")

    task_counts: dict[str, dict[str, int]] = {}
    for task in sorted(TASKS):
        fresh = fresh_by_task[task]
        task_counts[task] = {
            "raw_scene_groups": len(groups_by_task[task]),
            "prior_overlap_scene_groups": len(groups_by_task[task] & prior_groups),
            "fresh_scene_groups": len(fresh),
            "train_scene_groups": len(fresh & train),
            "validation_scene_groups": len(fresh & validation),
            "fresh_episodes": sum(episodes_by_group[task][g] for g in fresh),
            "train_episodes": sum(episodes_by_group[task][g] for g in fresh & train),
            "validation_episodes": sum(
                episodes_by_group[task][g] for g in fresh & validation
            ),
        }

    membership = {
        group: sum(group in groups for groups in fresh_by_task.values())
        for group in all_fresh
    }
    split_payload = {
        "schema_version": 1,
        "id": "robocasa365-five-task-fresh-scene-split-20261208",
        "dataset_revision": DATASET_REVISION,
        "seed": seed,
        "algorithm": (
            "sort fresh scene-group IDs by SHA256(f'{seed}:{group}'); first "
            "ceil(20%) validation, remainder train"
        ),
        "train_scene_groups": sorted(train),
        "validation_scene_groups": sorted(validation),
    }
    split_canonical = json.dumps(split_payload, sort_keys=True, separators=(",", ":")).encode()
    return {
        "schema_version": 1,
        "id": "robocasa365-five-task-union-data-screen-20261208",
        "status": "GROUP_SPLIT_FEASIBLE_CANDIDATE_NOT_ADMITTED_FOR_FIT",
        "dataset_revision": DATASET_REVISION,
        "license": "CC-BY-4.0",
        "prior_archive_count": len(inventory),
        "candidate_tasks": sorted(TASKS),
        "candidate_raw_scene_groups": len(set().union(*groups_by_task.values())),
        "candidate_groups_overlapping_prior": len(
            set().union(*groups_by_task.values()) & prior_groups
        ),
        "fresh_unique_scene_groups": len(all_fresh),
        "fresh_scene_group_memberships_in_multiple_tasks": sum(n > 1 for n in membership.values()),
        "exact_video_sha256_overlap_across_candidate_tasks": 0,
        "unique_video_sha256_count": len(all_videos),
        "train_scene_group_count": len(train),
        "validation_scene_group_count": len(validation),
        "fresh_episode_count": sum(v["fresh_episodes"] for v in task_counts.values()),
        "train_episode_count": sum(v["train_episodes"] for v in task_counts.values()),
        "validation_episode_count": sum(v["validation_episodes"] for v in task_counts.values()),
        "task_counts": task_counts,
        "source_audit_sha256": {
            "four_task_collection": FOUR_TASK_AUDIT_SHA256,
            "get_toasted_bread": TOAST_AUDIT_SHA256,
            "five_task_receipt": RECEIPT_SHA256,
        },
        "group_split": split_payload,
        "group_split_canonical_sha256": hashlib.sha256(split_canonical).hexdigest(),
        "limitations": [
            "Fresh means absent from 14 pinned prior local archives; it does not "
            "establish global or pretraining independence.",
            "Each task has only 8 to 14 validation scene groups; this is a pilot, "
            "not a high-precision quality benchmark.",
            "MultistepSteaming has sparse per-instruction fresh group support; "
            "its 64 variants are not independent tasks.",
            "The data provide video, proprioception, actions, sparse rewards, "
            "and terminal flags, but no audio or supplied-option probabilities.",
            "GetToastedBread stage labels need privileged simulator replay; they "
            "were not generated or treated as human labels.",
            "No model, feature extraction, fitting, or validation scoring was performed.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--four-task-audit", type=Path, required=True)
    parser.add_argument("--toast-audit", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {args.output}")
    four, _ = _read_pinned(args.four_task_audit, FOUR_TASK_AUDIT_SHA256)
    toast, _ = _read_pinned(args.toast_audit, TOAST_AUDIT_SHA256)
    receipt, receipt_hash = _archive_receipt(args.receipt)
    if receipt_hash != RECEIPT_SHA256:
        raise ValueError("receipt digest changed after parsing")
    result = build_split(four, toast, receipt)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "group-split-and-audit.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in result.items() if k != "group_split"}, indent=2))


if __name__ == "__main__":
    main()
