"""Measure group-first AVATAR choice coverage using TRAIN annotations only."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from scripts.build_avatar_option_choices import _build_split, _load_single_sound_rows

EXPECTED_TRAIN_SIDECAR_SHA256 = (
    "90adbf04450e0854fdb379dbcceb6aaa73790b205c08f1cf6c2cb786b6710a57"
)


def assign_group_fold(group: str, *, seed: int, fold_count: int) -> int:
    if fold_count < 2:
        raise ValueError("fold_count must be at least 2")
    digest = hashlib.sha256(f"{seed}\0{group}".encode()).digest()
    return int.from_bytes(digest, "big") % fold_count


def connected_component_sizes(edges: list[list[str]]) -> list[int]:
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        parent.setdefault(node, node)
        if parent[node] != node:
            parent[node] = find(parent[node])
        return parent[node]

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for edge in edges:
        if edge:
            anchor = edge[0]
            find(anchor)
            for node in edge[1:]:
                union(anchor, node)
    sizes = Counter(find(node) for node in parent)
    return sorted(sizes.values(), reverse=True)


def cross_fold_overlap_count(parts: list[set[str]]) -> int:
    return sum(
        len(left & right)
        for index, left in enumerate(parts)
        for right in parts[index + 1 :]
    )


def hash_train_tree(train_dir: Path) -> dict[str, Any]:
    files = sorted(train_dir.rglob("*.json"))
    digest = hashlib.sha256()
    total_bytes = 0
    for path in files:
        relative = path.relative_to(train_dir).as_posix()
        contents = path.read_bytes()
        total_bytes += len(contents)
        file_hash = hashlib.sha256(contents).hexdigest()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_hash.encode("ascii"))
        digest.update(b"\n")
    return {
        "json_file_count": len(files),
        "total_bytes": total_bytes,
        "sorted_relative_path_and_file_sha256_digest": digest.hexdigest(),
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def audit_group_first_split(
    *,
    annotations_root: Path,
    train_sidecar_path: Path,
    seed: int = 17,
    fold_count: int = 5,
) -> dict[str, Any]:
    train_dir = annotations_root / "train"
    if not train_dir.is_dir():
        raise ValueError("annotations_root must contain the pinned TRAIN directory")

    sidecar_bytes = train_sidecar_path.read_bytes()
    sidecar_sha256 = hashlib.sha256(sidecar_bytes).hexdigest()
    if sidecar_sha256 != EXPECTED_TRAIN_SIDECAR_SHA256:
        raise ValueError("frozen TRAIN sidecar hash mismatch")
    sidecar_rows = [json.loads(line) for line in sidecar_bytes.splitlines() if line]
    source_rows = _load_single_sound_rows(annotations_root, "train")
    if len(sidecar_rows) != 11_995:
        raise ValueError("unexpected frozen TRAIN choice row count")

    source_group_edges = [
        [row["audio_source_group"], *row["option_source_groups"]]
        for row in sidecar_rows
    ]
    candidate_asset_edges = [row["option_asset_keys"] for row in sidecar_rows]
    old_group_components = connected_component_sizes(source_group_edges)
    old_asset_components = connected_component_sizes(candidate_asset_edges)

    folds: list[list[dict[str, Any]]] = [[] for _ in range(fold_count)]
    all_groups = {row["source_group"] for row in source_rows}
    group_to_fold = {
        group: assign_group_fold(group, seed=seed, fold_count=fold_count)
        for group in all_groups
    }
    for row in source_rows:
        folds[group_to_fold[row["source_group"]]].append(row)

    fold_reports = []
    fold_group_sets: list[set[str]] = []
    fold_asset_sets: list[set[str]] = []
    total_generated = 0
    total_source_rows = 0
    for fold_index, rows in enumerate(folds):
        examples, sidecars, builder_report = _build_split(
            rows,
            seed=seed,
            split=f"group-first-fold-{fold_index}",
            cross_source_positive=True,
        )
        groups = {row["source_group"] for row in rows}
        selected_groups = {
            group
            for sidecar in sidecars
            for group in sidecar["option_source_groups"]
        }
        selected_assets = {
            asset
            for sidecar in sidecars
            for asset in sidecar["option_asset_keys"]
        }
        if not selected_groups.issubset(groups):
            raise ValueError("choice builder crossed a group-first fold boundary")
        fold_group_sets.append(groups)
        fold_asset_sets.append(selected_assets)
        total_source_rows += len(rows)
        total_generated += len(examples)
        fold_reports.append(
            {
                "fold": fold_index,
                "train_source_rows": len(rows),
                "unique_source_groups": len(groups),
                "source_categories": len({row["category"] for row in rows}),
                "generated_choice_rows": len(examples),
                "skipped_rows": builder_report[
                    "skipped_without_three_distinct_negative_categories_and_groups"
                ],
                "unique_query_assets": builder_report["unique_target_assets"],
                "unique_candidate_assets": builder_report["unique_option_assets"],
                "target_option_position_counts": builder_report[
                    "target_option_position_counts"
                ],
                "all_rows_have_four_distinct_candidate_categories": builder_report[
                    "candidate_categories_unique_within_row"
                ],
                "all_rows_have_four_distinct_candidate_source_groups": builder_report[
                    "candidate_source_groups_unique_within_row"
                ],
            }
        )

    group_cross_fold_overlap = cross_fold_overlap_count(fold_group_sets)
    asset_cross_fold_overlap = cross_fold_overlap_count(fold_asset_sets)
    if group_cross_fold_overlap or asset_cross_fold_overlap:
        raise ValueError("group-first folds share source groups or candidate assets")

    return {
        "schema_version": 1,
        "status": "TRAIN_ONLY_GROUP_FIRST_SPLIT_FEASIBILITY",
        "seed": seed,
        "fold_count": fold_count,
        "source": {
            "annotations_train_tree": hash_train_tree(train_dir),
            "frozen_choice_train_sidecar_sha256": sidecar_sha256,
            "frozen_choice_train_rows": len(sidecar_rows),
            "source_annotation_rows": len(source_rows),
            "unique_source_groups": len(all_groups),
        },
        "frozen_post_pairing_partition": {
            "source_group_connected_components": len(old_group_components),
            "largest_source_group_component": max(old_group_components, default=0),
            "candidate_asset_connected_components": len(old_asset_components),
            "largest_candidate_asset_component": max(old_asset_components, default=0),
        },
        "group_first_partition": {
            "algorithm": "sha256(seed + NUL + source_group), full digest modulo fold_count",
            "folds": fold_reports,
            "generated_rows_total": total_generated,
            "source_rows_total": total_source_rows,
            "retained_row_fraction": total_generated / total_source_rows
            if total_source_rows
            else 0.0,
            "cross_fold_source_group_overlap": group_cross_fold_overlap,
            "cross_fold_candidate_asset_overlap": asset_cross_fold_overlap,
            "choice_contract": (
                "one same-category positive from a different source group and timestamp; "
                "three negative categories from distinct groups within the same fold"
            ),
        },
        "scope_and_limits": {
            "read_only": True,
            "train_annotations_only": True,
            "validation_or_test_read": False,
            "media_read": False,
            "model_or_gpu_used": False,
            "training_or_quality_evaluation_performed": False,
            "new_corpus_written": False,
            "source_rights_admitted_for_product": False,
            "hard_negative_similarity_verified": False,
            "independent_both_modalities_required_task_established": False,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations-root", type=Path, required=True)
    parser.add_argument("--train-sidecar", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("refusing to overwrite an existing audit output")
    result = audit_group_first_split(
        annotations_root=args.annotations_root,
        train_sidecar_path=args.train_sidecar,
        seed=args.seed,
        fold_count=args.folds,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
