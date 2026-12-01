"""Describe target action-label quality from the immutable one-shot predictions.

This is an exposed-target diagnostic only. It does not load a model, refit,
select a checkpoint, or use these labels to change any experiment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_records(records: list[dict], expected_sha256: str) -> None:
    if not records:
        raise ValueError("prediction file is empty")
    sample_ids = [str(row.get("sample_id", "")) for row in records]
    if any(not sample_id for sample_id in sample_ids):
        raise ValueError("prediction row is missing sample_id")
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("prediction sample IDs are not unique")
    if any(row.get("task") not in {"PrepareCoffee", "LoadDishwasher"} for row in records):
        raise ValueError("prediction contains an unexpected target task")
    if any(not row.get("scene_group") for row in records):
        raise ValueError("prediction row is missing scene_group")
    if any(len(row.get("action_target", [])) != 12 for row in records):
        raise ValueError("every action target must contain 12 dimensions")
    if any(
        len(row.get("source_train_global_mean_action_prediction", [])) != 12
        for row in records
    ):
        raise ValueError("every source-mean baseline must contain 12 dimensions")
    if len(expected_sha256) != 64 or any(
        ch not in "0123456789abcdef" for ch in expected_sha256
    ):
        raise ValueError("result file lacks a valid target-prediction SHA-256")
    if any(
        len(row.get("cross_attention_action_only", {}).get("full", [])) != 12
        or len(row.get("cross_attention_multitask", {}).get("none", [])) != 12
        for row in records
    ):
        raise ValueError("every saved action prediction must contain 12 dimensions")


def _finite_matrix(records: list[dict], key: str) -> np.ndarray:
    values = np.asarray([row[key] for row in records], dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError(f"{key} must be a finite matrix")
    return values


def summarize(records: list[dict]) -> dict:
    tasks = {}
    for task in sorted({row["task"] for row in records}):
        rows = [row for row in records if row["task"] == task]
        target = _finite_matrix(rows, "action_target")
        baseline = _finite_matrix(rows, "source_train_global_mean_action_prediction")
        action_only = np.asarray(
            [row["cross_attention_action_only"]["full"] for row in rows], dtype=np.float64
        )
        multitask = np.asarray(
            [row["cross_attention_multitask"]["none"] for row in rows], dtype=np.float64
        )
        if action_only.shape != target.shape or multitask.shape != target.shape:
            raise ValueError("action prediction dimensions do not match targets")
        if not all(np.isfinite(matrix).all() for matrix in (baseline, action_only, multitask)):
            raise ValueError("action predictions contain non-finite values")

        by_dimension = []
        for dim in range(target.shape[1]):
            channel = target[:, dim]
            by_dimension.append(
                {
                    "dimension": dim,
                    "unique_target_values_exact": int(np.unique(channel).size),
                    "mean": float(channel.mean()),
                    "std": float(channel.std()),
                    "min": float(channel.min()),
                    "max": float(channel.max()),
                    "zero_fraction": float(np.mean(np.isclose(channel, 0.0, atol=1e-7))),
                    "boundary_fraction_abs_ge_0_999": float(np.mean(np.abs(channel) >= 0.999)),
                    "source_train_mean_mae": float(np.mean(np.abs(channel - baseline[:, dim]))),
                    "action_only_mae": float(np.mean(np.abs(channel - action_only[:, dim]))),
                    "multitask_mae": float(np.mean(np.abs(channel - multitask[:, dim]))),
                }
            )

        grouped: dict[tuple[int, str], list[dict]] = defaultdict(list)
        for row in rows:
            grouped[(int(row["episode_index"]), str(row["scene_group"]))].append(row)
        episode_pair_count = 0
        unchanged_all_dimensions = 0
        adjacent_delta_sum = np.zeros(target.shape[1], dtype=np.float64)
        for episode_rows in grouped.values():
            episode_rows.sort(key=lambda row: int(row["query_frame_index"]))
            episode_values = np.asarray(
                [row["action_target"] for row in episode_rows], dtype=np.float64
            )
            if len(episode_values) < 2:
                continue
            changes = np.abs(np.diff(episode_values, axis=0))
            adjacent_delta_sum += changes.sum(axis=0)
            unchanged_rows = np.all(np.isclose(changes, 0.0, atol=1e-7), axis=1)
            unchanged_all_dimensions += int(unchanged_rows.sum())
            episode_pair_count += len(changes)

        scenes = {str(row["scene_group"]) for row in rows}
        tasks[task] = {
            "window_count": len(rows),
            "episode_count": len(grouped),
            "scene_group_count": len(scenes),
            "source_mean_macro_dimension_mae": float(
                np.mean([metric["source_train_mean_mae"] for metric in by_dimension])
            ),
            "action_only_macro_dimension_mae": float(
                np.mean([metric["action_only_mae"] for metric in by_dimension])
            ),
            "multitask_macro_dimension_mae": float(
                np.mean([metric["multitask_mae"] for metric in by_dimension])
            ),
            "adjacent_sampled_window_pairs_within_episode": episode_pair_count,
            "adjacent_pairs_identical_on_all_12_action_dims": unchanged_all_dimensions,
            "adjacent_pairs_identical_fraction": (
                unchanged_all_dimensions / episode_pair_count if episode_pair_count else None
            ),
            "mean_abs_adjacent_sampled_action_delta_by_dimension": (
                (adjacent_delta_sum / episode_pair_count).tolist()
                if episode_pair_count
                else [None] * target.shape[1]
            ),
            "action_label_by_dimension": by_dimension,
        }
    return {
        "schema_version": 1,
        "diagnostic_type": "posthoc_descriptive_exposed_target_label_quality",
        "model_loaded": False,
        "inference_performed": False,
        "target_labels_used_for_fitting_selection_or_model_changes": False,
        "tasks": tasks,
        "total_window_count": len(records),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = json.loads(args.result.read_text(encoding="utf-8"))
    prediction_sha = sha256_file(args.predictions)
    if prediction_sha != result.get("target_predictions_sha256"):
        raise ValueError("prediction SHA-256 differs from immutable evaluation receipt")
    records = [
        json.loads(line)
        for line in args.predictions.read_text(encoding="utf-8").splitlines()
        if line
    ]
    validate_records(records, prediction_sha)
    report = summarize(records)
    report["input_prediction_sha256"] = prediction_sha
    report["input_evaluation_result_sha256"] = sha256_file(args.result)
    report["input_evaluation_result_declared_sha256"] = result.get("target_predictions_sha256")
    report["analyzer_source_sha256"] = sha256_file(Path(__file__))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "windows": report["total_window_count"]}))


if __name__ == "__main__":
    main()
