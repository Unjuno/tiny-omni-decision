"""Evaluate a fixed 50:50 ensemble from preserved RoboCasa predictions only."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ARMS = ("cross_attention_multitask", "late_fusion_multitask")
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 17


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _softmax(values: list[float]) -> list[float]:
    peak = max(values)
    exps = [math.exp(value - peak) for value in values]
    total = sum(exps)
    return [value / total for value in exps]


def _metrics(rows: list[dict[str, Any]], prediction_key: str) -> dict[str, float | int]:
    errors = [
        abs(float(prediction) - float(target))
        for row in rows
        for prediction, target in zip(
            row[prediction_key], row["action_target_normalized"], strict=True
        )
    ]
    return {"count": len(rows), "normalized_action_mae": statistics.mean(errors)}


def _stage_metrics(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    count = len(rows)
    correct = 0
    nll = 0.0
    brier = 0.0
    confidence = []
    for row in rows:
        probs = row["stage_probabilities"]
        target = int(row["stage_target"])
        predicted = max(range(len(probs)), key=probs.__getitem__)
        correct += int(predicted == target)
        nll -= math.log(max(probs[target], 1e-12))
        brier += sum((prob - int(index == target)) ** 2 for index, prob in enumerate(probs))
        confidence.append((max(probs), int(predicted == target)))
    bins = [[] for _ in range(15)]
    for item in confidence:
        index = min(14, int(item[0] * 15))
        bins[index].append(item)
    ece = sum(
        len(items)
        / count
        * abs(statistics.mean(conf for conf, _ in items) - statistics.mean(ok for _, ok in items))
        for items in bins
        if items
    )
    return {
        "count": count,
        "accuracy": correct / count,
        "nll": nll / count,
        "brier": brier / count,
        "ece_15_bins": ece,
        "mean_confidence": statistics.mean(conf for conf, _ in confidence),
    }


def _scene_bootstrap(
    ensemble_rows: list[dict[str, Any]],
    arm_rows: list[dict[str, Any]],
    scene_by_id: dict[str, str],
) -> dict[str, Any]:
    """Paired group bootstrap for normalized action MAE: ensemble minus arm."""
    if len(ensemble_rows) != len(arm_rows):
        raise ValueError("paired bootstrap inputs differ in row count")
    if [row["sample_id"] for row in ensemble_rows] != [row["sample_id"] for row in arm_rows]:
        raise ValueError("paired bootstrap sample IDs differ")
    groups = sorted({scene_by_id[row["sample_id"]] for row in ensemble_rows})
    tasks = sorted({row["task"] for row in ensemble_rows})
    ensemble_errors: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    arm_errors: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for ensemble_row, arm_row in zip(ensemble_rows, arm_rows, strict=True):
        group = scene_by_id[ensemble_row["sample_id"]]
        task = ensemble_row["task"]
        target = ensemble_row["action_target_normalized"]
        for row, output, target_dict in (
            (ensemble_errors, ensemble_row["action_prediction_normalized"], target),
            (
                arm_errors,
                arm_row["action_prediction_normalized"],
                arm_row["action_target_normalized"],
            ),
        ):
            error = [
                abs(float(value) - float(truth))
                for value, truth in zip(output, target_dict, strict=True)
            ]
            row[group][task].append(sum(error) / len(error))
    # Build per-group sums and counts so duplicated sampled groups have exact weights.
    ensemble_sums = {
        group: {task: sum(ensemble_errors[group].get(task, [])) for task in tasks}
        for group in groups
    }
    arm_sums = {
        group: {task: sum(arm_errors[group].get(task, [])) for task in tasks} for group in groups
    }
    counts = {
        group: {task: len(ensemble_errors[group].get(task, [])) for task in tasks}
        for group in groups
    }

    def macro(multiplicity: Counter[str], values: dict[str, dict[str, float]]) -> float:
        task_means = []
        for task in tasks:
            total = sum(multiplicity[group] * values[group][task] for group in groups)
            count = sum(multiplicity[group] * counts[group][task] for group in groups)
            if count:
                task_means.append(total / count)
        return statistics.mean(task_means)

    point = macro(Counter({group: 1 for group in groups}), ensemble_sums) - macro(
        Counter({group: 1 for group in groups}), arm_sums
    )
    rng = random.Random(BOOTSTRAP_SEED)
    samples = []
    for _ in range(BOOTSTRAP_REPLICATES):
        multiplicity = Counter(rng.choices(groups, k=len(groups)))
        samples.append(macro(multiplicity, ensemble_sums) - macro(multiplicity, arm_sums))
    samples.sort()
    return {
        "group_count": len(groups),
        "replicates": BOOTSTRAP_REPLICATES,
        "seed": BOOTSTRAP_SEED,
        "method": "paired scene-group bootstrap; percentile 95% interval",
        "ensemble_minus_arm_macro_normalized_action_mae": point,
        "percentile_95_interval": [samples[249], samples[9749]],
    }


def ensemble_predictions(
    left: list[dict[str, Any]], right: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    if not left or len(left) != len(right):
        raise ValueError("prediction arms must be nonempty and have equal row counts")
    ensemble = []
    for index, (a, b) in enumerate(zip(left, right, strict=True)):
        if a["sample_id"] != b["sample_id"]:
            raise ValueError(f"sample identity/order mismatch at row {index}")
        for target_key in (
            "action_target_normalized",
            "action_target_raw",
            "future_state_target_normalized",
            "stage_target",
        ):
            if a.get(target_key) != b.get(target_key):
                raise ValueError(f"target mismatch for {a['sample_id']} ({target_key})")
        out = {
            "sample_id": a["sample_id"],
            "action_target_normalized": a["action_target_normalized"],
            "action_target_raw": a["action_target_raw"],
            "future_state_target_normalized": a["future_state_target_normalized"],
            "stage_target": a["stage_target"],
        }
        for key in (
            "action_prediction_normalized",
            "action_prediction_raw",
            "future_state_prediction_normalized",
        ):
            if len(a[key]) != len(b[key]):
                raise ValueError(f"output shape mismatch for {a['sample_id']} ({key})")
            out[key] = [(float(x) + float(y)) / 2 for x, y in zip(a[key], b[key], strict=True)]
        logits_a, logits_b = a["stage_logits"], b["stage_logits"]
        if (logits_a is None) != (logits_b is None):
            raise ValueError(f"stage-label presence mismatch for {a['sample_id']}")
        if logits_a is None:
            out["stage_probabilities"] = None
        else:
            pa, pb = _softmax(logits_a), _softmax(logits_b)
            if len(pa) != len(pb):
                raise ValueError(f"stage output shape mismatch for {a['sample_id']}")
            out["stage_probabilities"] = [(x + y) / 2 for x, y in zip(pa, pb, strict=True)]
        ensemble.append(out)
    return ensemble


def evaluate(
    arms: dict[str, list[dict[str, Any]]], records: list[dict[str, Any]]
) -> dict[str, Any]:
    if set(arms) != set(ARMS):
        raise ValueError("exactly the two predeclared multi-task arms are required")
    validation_records = [row for row in records if row.get("split") == "validation"]
    scene_by_id = {row["sample_id"]: row["scene_group"] for row in validation_records}
    task_by_id = {row["sample_id"]: row["task"] for row in validation_records}
    if len(scene_by_id) != len(validation_records):
        raise ValueError("sample records contain duplicate validation IDs")
    expected_ids = [row["sample_id"] for row in validation_records]
    for name, data in arms.items():
        if [row["sample_id"] for row in data] != expected_ids:
            raise ValueError(f"{name} predictions do not exactly match validation ID order")
    if any(row["sample_id"] not in scene_by_id for data in arms.values() for row in data):
        raise ValueError("prediction ID missing from validation sample records")
    if any(
        row.get("task", task_by_id[row["sample_id"]]) != task_by_id[row["sample_id"]]
        for data in arms.values()
        for row in data
    ):
        raise ValueError("prediction task differs from frozen validation records")
    left, right = (arms[name] for name in ARMS)
    combined = ensemble_predictions(left, right)
    for row in combined:
        row["task"] = task_by_id[row["sample_id"]]
    rows_by_arm = {**arms, "equal_weight_ensemble": combined}
    results: dict[str, Any] = {}
    for name, rows in rows_by_arm.items():
        stage_rows = [
            row
            for row in rows
            if row["stage_target"] is not None and int(row["stage_target"]) >= 0
        ]
        results[name] = {
            "count": len(rows),
            "normalized_action_mae_by_task": {
                task: _metrics(
                    [row for row in rows if task_by_id[row["sample_id"]] == task],
                    "action_prediction_normalized",
                )["normalized_action_mae"]
                for task in sorted(set(task_by_id.values()))
            },
            "future_state_normalized_mae_by_task": {
                task: statistics.mean(
                    abs(float(x) - float(y))
                    for row in rows
                    if task_by_id[row["sample_id"]] == task
                    for x, y in zip(
                        row["future_state_prediction_normalized"],
                        row["future_state_target_normalized"],
                        strict=True,
                    )
                )
                for task in sorted(set(task_by_id.values()))
            },
            "stage_metrics": _stage_metrics(
                [
                    {
                        **row,
                        "stage_probabilities": _softmax(row["stage_logits"])
                        if row.get("stage_logits") is not None
                        else row["stage_probabilities"],
                    }
                    for row in stage_rows
                ]
            )
            if stage_rows
            else None,
            "stage_metrics_by_task": {
                task: _stage_metrics(
                    [
                        {
                            **row,
                            "stage_probabilities": _softmax(row["stage_logits"])
                            if row.get("stage_logits") is not None
                            else row["stage_probabilities"],
                        }
                        for row in stage_rows
                        if task_by_id[row["sample_id"]] == task
                    ]
                )
                for task in sorted(set(task_by_id.values()))
                if any(task_by_id[row["sample_id"]] == task for row in stage_rows)
            },
        }
    results["paired_scene_bootstrap"] = {
        arm: _scene_bootstrap(combined, arms[arm], scene_by_id)
        for arm in ("cross_attention_multitask", "late_fusion_multitask")
    }
    return {"metrics": results, "ensemble_predictions": combined}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--sample-records", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.artifact_root.resolve(strict=True)
    records_path = args.sample_records.resolve(strict=True)
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    arm_rows = {name: _read_jsonl(root / name / "validation-predictions.jsonl") for name in ARMS}
    result = evaluate(arm_rows, _read_jsonl(records_path))
    output.mkdir(parents=True, exist_ok=False)
    prediction_path = output / "equal-weight-ensemble-predictions.jsonl"
    prediction_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in result["ensemble_predictions"]),
        encoding="utf-8",
    )
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    arm_metadata = {}
    stage_class_order: list[str] | None = None
    for name in ARMS:
        arm_dir = root / name
        arm_result_path = arm_dir / "result.json"
        arm_result = json.loads(arm_result_path.read_text(encoding="utf-8"))
        current_stage_order = arm_result["best_validation_metrics"]["stage"]["class_names"]
        if stage_class_order is None:
            stage_class_order = current_stage_order
        elif current_stage_order != stage_class_order:
            raise ValueError("stage output class order differs between ensemble arms")
        checkpoint_path = arm_dir / "best.pt"
        checkpoint_hash = _sha256(checkpoint_path)
        arm_metadata[name] = {
            "result_sha256": _sha256(arm_result_path),
            "prediction_sha256": _sha256(arm_dir / "validation-predictions.jsonl"),
            "best_checkpoint_file_sha256": checkpoint_hash,
            "best_checkpoint_recorded_sha256": arm_result["best_checkpoint_sha256"],
            "best_epoch": arm_result["best_epoch"],
            "stage_class_order": current_stage_order,
            "best_checkpoint_hash_matches": (
                checkpoint_hash == arm_result["best_checkpoint_sha256"]
            ),
        }
    report = {
        "status": "COMPLETE_EXPOSED_VALIDATION_ENSEMBLE_DIAGNOSTIC",
        "scope": (
            "fixed 50:50 ensemble of two existing multi-task readouts; "
            "no fitting or checkpoint selection"
        ),
        "source_commit": commit,
        "script_sha256": _sha256(Path(__file__).resolve()),
        "arm_order": list(ARMS),
        "arms": arm_metadata,
        "ensemble_rule": (
            "mean normalized/raw action and future-state outputs; "
            "mean each arm's stage softmax probabilities"
        ),
        "validation_exposure": (
            "already used for checkpoint selection and prior diagnostics; "
            "results are exploratory and not blind"
        ),
        "bootstrap": {"replicates": BOOTSTRAP_REPLICATES, "seed": BOOTSTRAP_SEED},
        "input_hashes": {
            "sample_records": _sha256(records_path),
            **{name: _sha256(root / name / "validation-predictions.jsonl") for name in ARMS},
        },
        "prediction_file_sha256": _sha256(prediction_path),
        "metrics": result["metrics"],
        "product_promotion": False,
        "training_or_gpu_used": False,
    }
    (output / "result.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
