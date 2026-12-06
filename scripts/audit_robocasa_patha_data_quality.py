"""Audit the fixed RoboCasa Path A cache for group support and target imbalance."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ordered_id_sha256(values: list[str]) -> str:
    return hashlib.sha256(("\n".join(values) + "\n").encode("utf-8")).hexdigest()


def summarize_split(arrays: dict[str, np.ndarray], split: str) -> dict[str, Any]:
    sample_ids = arrays[f"{split}_sample_ids"].astype(str).tolist()
    groups = arrays[f"{split}_group_ids"].astype(str).tolist()
    episodes = arrays[f"{split}_episode_ids"].astype(int).tolist()
    media = arrays[f"{split}_video_sha256"].astype(str).tolist()
    instructions = arrays[f"{split}_task_texts"].astype(str).tolist()
    stages = arrays[f"{split}_stage_targets"].astype(int).tolist()
    transitions = arrays[f"{split}_gripper_change_targets"].astype(int).tolist()
    aligned = (groups, episodes, media, instructions, stages, transitions)
    if not sample_ids or any(len(column) != len(sample_ids) for column in aligned):
        raise ValueError(f"{split} sample metadata and targets are empty or misaligned")
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError(f"{split} contains duplicate sample IDs")
    if set(transitions) - {0, 1}:
        raise ValueError(f"{split} gripper target contains values outside {{0, 1}}")

    group_stage_counts: dict[str, Counter[int]] = defaultdict(Counter)
    group_transition_counts: dict[str, Counter[int]] = defaultdict(Counter)
    for group, stage, transition in zip(groups, stages, transitions, strict=True):
        group_stage_counts[group][stage] += 1
        group_transition_counts[group][transition] += 1
    stage_counts = Counter(stages)
    transition_counts = Counter(transitions)
    group_sizes = Counter(groups)
    transition_prevalence = [
        counts[1] / sum(counts.values()) for counts in group_transition_counts.values()
    ]
    return {
        "examples": len(sample_ids),
        "groups": len(set(groups)),
        "episodes": len(set(episodes)),
        "unique_video_assets": len(set(media)),
        "unique_instructions": len(set(instructions)),
        "sample_id_order_sha256": ordered_id_sha256(sample_ids),
        "stage_counts": {str(key): stage_counts[key] for key in sorted(stage_counts)},
        "stage_supporting_groups": {
            str(stage): sum(counts[stage] > 0 for counts in group_stage_counts.values())
            for stage in sorted(stage_counts)
        },
        "gripper_transition_counts": {
            str(key): transition_counts[key] for key in sorted(transition_counts)
        },
        "groups_with_positive_gripper_transitions": sum(
            counts[1] > 0 for counts in group_transition_counts.values()
        ),
        "examples_per_group_min_max": [min(group_sizes.values()), max(group_sizes.values())],
        "gripper_positive_fraction_per_group_min_max": [
            min(transition_prevalence),
            max(transition_prevalence),
        ],
    }


def selected_train_validation_gaps(
    run_metadata: dict[str, Any], history: list[dict[str, Any]]
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    metric_keys = (
        "accuracy",
        "balanced_accuracy",
        "nll",
        "macro_nll",
        "brier",
        "macro_brier",
        "ece_15",
    )
    for name, candidate in run_metadata["candidates"].items():
        best_epoch = candidate.get("best_epoch")
        if best_epoch is None:
            continue
        record = next(
            (
                item
                for item in history
                if item.get("variant") == name and item.get("epoch") == best_epoch
            ),
            None,
        )
        if record is None:
            raise ValueError(f"training history is missing selected epoch for {name}")
        train = record["train_metrics"]
        validation = candidate["validation"]
        result[name] = {
            "selected_epoch": best_epoch,
            "train_metrics_at_selected_epoch": {
                key: train[key] for key in metric_keys
            },
            "validation_metrics_at_selected_checkpoint": {
                key: validation[key] for key in metric_keys
            },
            "train_minus_validation": {
                key: train[key] - validation[key] for key in metric_keys
            },
            "validation_count": validation["count"],
            "selector": candidate["selector"],
        }
    return result


def audit(
    feature_path: Path,
    feature_metadata_path: Path,
    run_metadata_path: Path,
    history_path: Path,
) -> dict[str, Any]:
    feature_metadata = json.loads(feature_metadata_path.read_text(encoding="utf-8"))
    run_metadata = json.loads(run_metadata_path.read_text(encoding="utf-8"))
    history = [
        json.loads(line)
        for line in history_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    feature_hash = sha256_file(feature_path)
    if feature_hash != feature_metadata.get("feature_file_sha256"):
        raise ValueError("feature cache SHA-256 differs from frozen extraction metadata")
    if run_metadata.get("feature_sha256") != feature_hash:
        raise ValueError("feature cache SHA-256 differs from readout run metadata")

    with np.load(feature_path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    splits = {split: summarize_split(arrays, split) for split in ("train", "validation")}
    for split in ("train", "validation"):
        expected = feature_metadata["sample_id_order_sha256"][split]
        if splits[split]["sample_id_order_sha256"] != expected:
            raise ValueError(f"{split} sample ID order differs from frozen extraction metadata")
    group_overlap = sorted(
        set(arrays["train_group_ids"].astype(str).tolist())
        & set(arrays["validation_group_ids"].astype(str).tolist())
    )
    media_overlap = sorted(
        set(arrays["train_video_sha256"].astype(str).tolist())
        & set(arrays["validation_video_sha256"].astype(str).tolist())
    )
    if group_overlap or media_overlap:
        raise ValueError("feature cache contains train/validation group or media overlap")
    for split in ("train", "validation"):
        expected_examples = run_metadata[f"{split}_examples"]
        if splits[split]["examples"] != expected_examples:
            raise ValueError(f"{split} example count differs from readout run metadata")

    return {
        "status": "PASS_FIXED_CACHE_INTEGRITY_WITH_TARGET_SUPPORT_WARNINGS",
        "feature_cache_sha256": feature_hash,
        "feature_metadata_sha256": sha256_file(feature_metadata_path),
        "run_metadata_sha256": sha256_file(run_metadata_path),
        "training_history_sha256": sha256_file(history_path),
        "split_group_overlap": group_overlap,
        "split_video_sha256_overlap": media_overlap,
        "splits": splits,
        "selected_train_validation_gaps": selected_train_validation_gaps(run_metadata, history),
        "interpretation_limits": [
            "Train metrics are descriptive and are not an independent generalization estimate.",
            "Validation contains only 15 layout/style groups and is used for checkpoint selection.",
            "The six stage classes are simulator annotations from one high-level task family.",
            (
                "The auxiliary transition target has unequal class support; accuracy alone is "
                "insufficient."
            ),
            (
                "This audit reads only the frozen development feature cache and existing run "
                "records; it does not access sealed or target data."
            ),
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--feature-metadata", type=Path, required=True)
    parser.add_argument("--run-metadata", type=Path, required=True)
    parser.add_argument("--training-history", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite audit output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    report = audit(
        args.features.resolve(strict=True),
        args.feature_metadata.resolve(strict=True),
        args.run_metadata.resolve(strict=True),
        args.training_history.resolve(strict=True),
    )
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "output": str(output)}, sort_keys=True))


if __name__ == "__main__":
    main()
