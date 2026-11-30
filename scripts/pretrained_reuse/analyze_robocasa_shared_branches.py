"""Scene-grouped paired uncertainty for the frozen RoboCasa validation run."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _macro_task_mean(values: np.ndarray, tasks: np.ndarray, weights: np.ndarray | None = None):
    task_values = []
    for task in sorted(set(tasks.tolist())):
        mask = tasks == task
        if weights is None:
            task_values.append(float(values[mask].mean()))
        else:
            task_weights = weights[mask]
            denominator = task_weights.sum()
            if denominator > 0:
                task_values.append(float(np.dot(values[mask], task_weights) / denominator))
    return float(np.mean(task_values))


def paired_group_bootstrap(
    *,
    left_errors: np.ndarray,
    right_errors: np.ndarray,
    group_ids: list[str],
    task_names: list[str],
    seed: int = 17,
    replicates: int = 10_000,
) -> dict:
    if not (len(left_errors) == len(right_errors) == len(group_ids) == len(task_names)):
        raise ValueError("paired arrays must have equal lengths")
    group_array = np.asarray(group_ids)
    task_array = np.asarray(task_names)
    groups = np.unique(group_array)
    if len(groups) < 2:
        raise ValueError("at least two independent scene groups are required")
    observed_left = _macro_task_mean(left_errors, task_array)
    observed_right = _macro_task_mean(right_errors, task_array)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(groups), size=(replicates, len(groups)))
    distributions = np.empty(replicates, dtype=np.float64)
    group_indices = {group: index for index, group in enumerate(groups)}
    for replicate_index, selected in enumerate(draws):
        multiplicity = np.bincount(selected, minlength=len(groups))
        row_weights = np.asarray(
            [multiplicity[group_indices[group]] for group in group_array], dtype=np.float64
        )
        distributions[replicate_index] = _macro_task_mean(
            right_errors, task_array, row_weights
        ) - _macro_task_mean(left_errors, task_array, row_weights)
    return {
        "groups": int(len(groups)),
        "samples": int(len(group_ids)),
        "replicates": replicates,
        "seed": seed,
        "interval_method": "paired scene-group bootstrap; percentile 95%; macro-average task means",
        "right_minus_left": observed_right - observed_left,
        "ci95": [float(value) for value in np.quantile(distributions, [0.025, 0.975])],
        "probability_right_lower": float(np.mean(distributions < 0)),
    }


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def analyze_run(run_dir: Path, records_path: Path, output_path: Path, *, replicates=10_000):
    records = _read_jsonl(records_path)
    validation_records = [row for row in records if row["split"] == "validation"]
    groups = [row["scene_group"] for row in validation_records]
    tasks = [row["task"] for row in validation_records]

    arm_names = {
        "late": "late_fusion_multitask",
        "cross_multi": "cross_attention_multitask",
        "cross_action": "cross_attention_action_only",
    }
    predictions = {}
    for key, arm in arm_names.items():
        path = run_dir / arm / "validation-predictions.jsonl"
        rows = _read_jsonl(path)
        if [row["sample_id"] for row in rows] != [row["sample_id"] for row in validation_records]:
            raise ValueError(f"validation prediction IDs/order differ for {arm}")
        predictions[key] = rows

    errors = {}
    for key, rows in predictions.items():
        raw = np.asarray(
            [
                np.abs(np.asarray(row["action_prediction_raw"]) - row["action_target_raw"]).mean()
                for row in rows
            ],
            dtype=np.float64,
        )
        normalized = np.asarray(
            [
                np.abs(
                    np.asarray(row["action_prediction_normalized"])
                    - row["action_target_normalized"]
                ).mean()
                for row in rows
            ],
            dtype=np.float64,
        )
        huber = np.asarray(
            [
                np.where(
                    np.abs(
                        np.asarray(row["action_prediction_normalized"])
                        - row["action_target_normalized"]
                    )
                    < 1.0,
                    0.5
                    * np.square(
                        np.asarray(row["action_prediction_normalized"])
                        - row["action_target_normalized"]
                    ),
                    np.abs(
                        np.asarray(row["action_prediction_normalized"])
                        - row["action_target_normalized"]
                    )
                    - 0.5,
                ).mean()
                for row in rows
            ],
            dtype=np.float64,
        )
        errors[key] = {"raw_mae": raw, "normalized_mae": normalized, "normalized_huber": huber}

    contrasts = {}
    for name, left, right in (
        ("cross_attention_multitask_vs_late_fusion_multitask", "late", "cross_multi"),
        ("cross_attention_multitask_vs_cross_attention_action_only", "cross_action", "cross_multi"),
    ):
        contrasts[name] = {
            metric: paired_group_bootstrap(
                left_errors=errors[left][metric],
                right_errors=errors[right][metric],
                group_ids=groups,
                task_names=tasks,
                replicates=replicates,
            )
            for metric in ("raw_mae", "normalized_mae", "normalized_huber")
        }

    stage_rows = []
    for row in predictions["cross_multi"]:
        if row.get("stage_target", -1) >= 0:
            stage_rows.append(row)
    if stage_rows:
        stage_ids = {row["sample_id"] for row in stage_rows}
        stage_records = [row for row in validation_records if row["sample_id"] in stage_ids]
        stage_groups = [row["scene_group"] for row in stage_records]
        left_by_id = {row["sample_id"]: row for row in predictions["late"]}
        right_by_id = {row["sample_id"]: row for row in predictions["cross_multi"]}
        target = np.asarray([row["stage_target"] for row in stage_rows], dtype=np.int64)
        late_accuracy = np.asarray(
            [
                int(np.argmax(left_by_id[row["sample_id"]]["stage_logits"]) == label)
                for row, label in zip(stage_rows, target, strict=True)
            ],
            dtype=np.float64,
        )
        cross_accuracy = np.asarray(
            [
                int(np.argmax(right_by_id[row["sample_id"]]["stage_logits"]) == label)
                for row, label in zip(stage_rows, target, strict=True)
            ],
            dtype=np.float64,
        )
        contrasts["cross_attention_multitask_vs_late_fusion_stage_accuracy"] = (
            paired_group_bootstrap(
                left_errors=1.0 - late_accuracy,
                right_errors=1.0 - cross_accuracy,
                group_ids=stage_groups,
                task_names=["PrepareCoffee"] * len(stage_rows),
                replicates=replicates,
            )
        )

    result = {
        "schema_version": 1,
        "status": "paired_development_validation_diagnostic",
        "run_summary_sha256": sha256_file(run_dir / "summary.json"),
        "source_records_sha256": sha256_file(records_path),
        "validation_samples": len(validation_records),
        "validation_scene_groups": len(set(groups)),
        "contrasts": contrasts,
        "selection_warning": (
            "validation was used for checkpoint selection; intervals are descriptive "
            "and not blind-test evidence"
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=10_000)
    args = parser.parse_args()
    result = analyze_run(args.run, args.records, args.output, replicates=args.replicates)
    print(
        json.dumps(
            {
                "validation_samples": result["validation_samples"],
                "validation_scene_groups": result["validation_scene_groups"],
                "output": str(args.output),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
