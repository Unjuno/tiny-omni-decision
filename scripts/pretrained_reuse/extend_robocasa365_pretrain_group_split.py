"""Extend a frozen RoboCasa PRETRAIN scene-group split without reassignment."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any


def extend_group_split(
    *,
    existing_train: set[str],
    existing_validation: set[str],
    candidate_groups: set[str],
    excluded_groups: set[str],
    seed: int = 17,
    validation_fraction: float = 0.20,
) -> dict[str, Any]:
    """Preserve old assignments; deterministically split only genuinely new groups."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be strictly between 0 and 1")
    if existing_train & existing_validation:
        raise ValueError("existing train and validation groups overlap")
    if (existing_train | existing_validation) & excluded_groups:
        raise ValueError("existing split contains a prior-use or reserved group")

    fresh = candidate_groups - excluded_groups
    existing = existing_train | existing_validation
    if not existing <= fresh:
        raise ValueError("existing split groups are missing from the candidate union")

    new_groups = fresh - existing
    target_validation = math.ceil(validation_fraction * len(fresh))
    add_validation = target_validation - len(existing_validation)
    if add_validation < 0 or add_validation > len(new_groups):
        raise ValueError("cannot preserve existing validation while meeting global fraction")

    ranked = sorted(
        new_groups,
        key=lambda group: hashlib.sha256(f"{seed}:{group}".encode()).hexdigest(),
    )
    validation = existing_validation | set(ranked[:add_validation])
    train = existing_train | set(ranked[add_validation:])
    if train & validation or train | validation != fresh:
        raise ValueError("extended split is incomplete or overlapping")

    return {
        "train_groups": sorted(train),
        "validation_groups": sorted(validation),
        "fresh_group_count": len(fresh),
        "new_group_count": len(new_groups),
        "new_validation_group_count": add_validation,
        "target_validation_group_count": target_validation,
        "seed": seed,
        "validation_fraction": validation_fraction,
        "algorithm": (
            "preserve existing assignments; rank only new groups by "
            "SHA256(seed:group_id), then fill validation to ceil(fraction*total)"
        ),
    }


def _read_json(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def _read_group_rows(paths: list[Path]) -> tuple[dict[str, set[str]], str]:
    groups_by_task: dict[str, set[str]] = {}
    digest = hashlib.sha256()
    for path in paths:
        raw = path.read_bytes()
        digest.update(str(path).encode())
        digest.update(hashlib.sha256(raw).digest())
        for line in raw.splitlines():
            if not line:
                continue
            row = json.loads(line)
            task = row.get("task")
            group = row.get("group_id")
            source_path = row.get("source_path", "")
            if not isinstance(task, str) or not task:
                raise ValueError("group row lacks task identity")
            if not isinstance(group, str) or not group:
                raise ValueError("group row lacks group identity")
            if not source_path.startswith("pretrain/"):
                raise ValueError("group row is outside PRETRAIN scope")
            groups_by_task.setdefault(task, set()).add(group)
    return groups_by_task, digest.hexdigest()


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _line_count(path: Path) -> int:
    return len(path.read_text(encoding="utf-8").splitlines())


def build_extension(
    *,
    existing_result_path: Path,
    existing_group_rows: list[Path],
    added_result_path: Path,
    added_group_rows: list[Path],
    prior_audit_path: Path,
    four_task_audit_path: Path,
    seed: int = 17,
    validation_fraction: float = 0.20,
) -> dict[str, Any]:
    """Validate pinned source receipts and produce one globally group-safe split."""
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from scripts.pretrained_reuse.audit_robocasa365_pretrain_groups import (
        KNOWN_EXPOSED_GROUPS,
        REVISION,
        _read_prior_groups,
    )

    existing_result, existing_hash = _read_json(existing_result_path)
    added_result, added_hash = _read_json(added_result_path)
    if existing_result.get("source", {}).get("revision") != REVISION:
        raise ValueError("existing result uses an unexpected dataset revision")
    if added_result.get("source", {}).get("revision") != REVISION:
        raise ValueError("added result uses an unexpected dataset revision")
    existing_status = "PASS_METADATA_GROUP_SPLIT_ONLY_NOT_DATA_QUALITY_OR_MODEL_QUALITY"
    if existing_result.get("status") != existing_status:
        raise ValueError("existing result is not a frozen group-split artifact")
    if added_result.get("status") != "PASS_PRETRAIN_GROUP_METADATA_AUDIT_NOT_MODEL_QUALITY":
        raise ValueError("added result is not a PRETRAIN group metadata audit")

    existing_map, existing_rows_hash = _read_group_rows(existing_group_rows)
    added_map, added_rows_hash = _read_group_rows(added_group_rows)
    expected_existing_hashes = {
        row["attempt"]: row["group_rows_sha256"]
        for row in existing_result.get("input_attempts", [])
    }
    if not expected_existing_hashes:
        raise ValueError("existing result lacks component group-row hashes")
    for path in existing_group_rows:
        if expected_existing_hashes.get(path.parent.name) != _file_sha256(path):
            raise ValueError(f"existing group rows do not match their result: {path}")
    if len(expected_existing_hashes) != len(existing_group_rows):
        raise ValueError("existing group-row inputs do not match the component receipts")
    if len(added_group_rows) != 1:
        raise ValueError("added result must have exactly one group-row file")
    if added_result.get("group_rows_sha256") != _file_sha256(added_group_rows[0]):
        raise ValueError("added group rows do not match their result receipt")

    expected_old_tasks = set(existing_result.get("task_unique_candidate_groups", {}))
    expected_new_tasks = {row["task"] for row in added_result.get("tasks", [])}
    if set(existing_map) != expected_old_tasks or set(added_map) != expected_new_tasks:
        raise ValueError("group-row tasks do not match their frozen task inventories")
    if sum(_line_count(path) for path in existing_group_rows) != int(
        existing_result["scope"]["pretrain_episode_identity_rows"]
    ):
        raise ValueError("existing group-row count does not match the combined result")
    added_row_count = sum(_line_count(path) for path in added_group_rows)
    if added_row_count != int(added_result["scope"]["pretrain_episode_identity_files_read"]):
        raise ValueError("added group-row count does not match its result")
    existing_train = set(existing_result["split"]["train_groups"])
    existing_validation = set(existing_result["split"]["validation_groups"])
    prior_groups, prior_summary = _read_prior_groups(prior_audit_path, four_task_audit_path)
    excluded_groups = prior_groups | set(KNOWN_EXPOSED_GROUPS)
    all_groups = set().union(*existing_map.values(), *added_map.values())
    existing_fresh_groups = set().union(*existing_map.values()) - excluded_groups
    if existing_train | existing_validation != existing_fresh_groups:
        raise ValueError("existing split does not cover exactly its fresh group IDs")
    added_split_groups = set(added_result["split"]["train_groups"]) | set(
        added_result["split"]["validation_groups"]
    )
    if added_split_groups != set().union(*added_map.values()) - excluded_groups:
        raise ValueError("added split does not cover exactly its fresh group IDs")

    split = extend_group_split(
        existing_train=existing_train,
        existing_validation=existing_validation,
        candidate_groups=all_groups,
        excluded_groups=excluded_groups,
        seed=seed,
        validation_fraction=validation_fraction,
    )
    train, validation = set(split["train_groups"]), set(split["validation_groups"])
    task_counts = {
        task: {
            "candidate_group_count": len(groups),
            "train_group_count": len(groups & train),
            "validation_group_count": len(groups & validation),
            "excluded_prior_or_reserved_count": len(groups & excluded_groups),
        }
        for task, groups in sorted(
            {task: existing_map.get(task, set()) | added_map.get(task, set())
             for task in existing_map.keys() | added_map.keys()}.items()
        )
    }
    split["task_group_counts"] = task_counts
    split["source_revision"] = REVISION
    split["status"] = "PASS_GROUP_SAFE_METADATA_SPLIT_ONLY_NOT_DATA_QUALITY_OR_MODEL_QUALITY"
    split["inputs"] = {
        "existing_result": {"path": str(existing_result_path), "sha256": existing_hash},
        "existing_group_rows_sha256": existing_rows_hash,
        "added_result": {"path": str(added_result_path), "sha256": added_hash},
        "added_group_rows_sha256": added_rows_hash,
        "prior_archive_audit": str(prior_audit_path),
        "four_task_audit": str(four_task_audit_path),
        "prior_archive_count": prior_summary["archive_count"],
        "prior_unique_scene_groups": prior_summary["unique_prior_scene_groups"],
    }
    split["scope"] = {
        "target_paths_used": False,
        "labels_or_parquet_read": False,
        "media_read": False,
        "model_fit_or_evaluation": False,
        "gpu_used": False,
    }
    return split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--existing-result", type=Path, required=True)
    parser.add_argument("--existing-group-rows", type=Path, nargs="+", required=True)
    parser.add_argument("--added-result", type=Path, required=True)
    parser.add_argument("--added-group-rows", type=Path, nargs="+", required=True)
    parser.add_argument("--prior-audit", type=Path, required=True)
    parser.add_argument("--four-task-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--validation-fraction", type=float, default=0.20)
    args = parser.parse_args()
    result = build_extension(
        existing_result_path=args.existing_result,
        existing_group_rows=args.existing_group_rows,
        added_result_path=args.added_result,
        added_group_rows=args.added_group_rows,
        prior_audit_path=args.prior_audit,
        four_task_audit_path=args.four_task_audit,
        seed=args.seed,
        validation_fraction=args.validation_fraction,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(
        json.dumps(
            {
                "status": result["status"],
                "fresh_groups": result["fresh_group_count"],
                "train_groups": len(result["train_groups"]),
                "validation_groups": len(result["validation_groups"]),
                "new_groups": result["new_group_count"],
                "new_validation_groups": result["new_validation_group_count"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
