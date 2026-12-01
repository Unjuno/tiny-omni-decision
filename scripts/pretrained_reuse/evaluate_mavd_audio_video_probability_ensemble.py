"""Evaluate one fixed audio/video probability ensemble from held-out predictions.

This post-hoc diagnostic does not fit or select models. It joins the existing
site-held-out audio-only and video-only Decision predictions by sample ID and
averages their probabilities with a fixed 50:50 weight.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

LEFT = "audio_only"
RIGHT = "video_only"
ENSEMBLE = "audio_video_probability_mean_50_50"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _metrics(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    targets = [int(row["target"]) for row in rows]
    probabilities = [min(1.0 - 1e-7, max(1e-7, float(row["probability_yes"]))) for row in rows]
    predictions = [int(probability >= 0.5) for probability in probabilities]
    count = len(rows)
    positives = sum(targets)
    negatives = count - positives
    recall = (
        sum(
            prediction == 1
            for prediction, target in zip(predictions, targets, strict=True)
            if target
        )
        / positives
        if positives
        else 0.0
    )
    specificity = (
        sum(
            prediction == 0
            for prediction, target in zip(predictions, targets, strict=True)
            if not target
        )
        / negatives
        if negatives
        else 0.0
    )
    confidence = [max(probability, 1.0 - probability) for probability in probabilities]
    correct = [
        int(prediction == target) for prediction, target in zip(predictions, targets, strict=True)
    ]
    ece = 0.0
    for bucket in range(15):
        lower = bucket / 15
        selected = [
            index for index, value in enumerate(confidence) if lower <= value < lower + 1 / 15
        ]
        if selected:
            average_accuracy = sum(correct[index] for index in selected) / len(selected)
            average_confidence = sum(confidence[index] for index in selected) / len(selected)
            ece += len(selected) / count * abs(average_accuracy - average_confidence)
    nll = (
        -sum(
            target * math.log(probability) + (1 - target) * math.log(1 - probability)
            for target, probability in zip(targets, probabilities, strict=True)
        )
        / count
    )
    return {
        "count": count,
        "positive_count": positives,
        "accuracy": sum(a == b for a, b in zip(predictions, targets, strict=True)) / count,
        "balanced_accuracy": (recall + specificity) / 2,
        "nll": nll,
        "brier": sum(
            (probability - target) ** 2
            for probability, target in zip(probabilities, targets, strict=True)
        )
        / count,
        "ece_15": ece,
        "mean_confidence": sum(confidence) / count,
    }


def evaluate_ensemble(input_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    paired: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for line_number, line in enumerate(
        input_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON on line {line_number}") from error
        condition = row.get("condition")
        if condition not in {LEFT, RIGHT}:
            continue
        sample_id = row.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError(f"Missing sample_id on line {line_number}")
        if condition in paired[sample_id]:
            raise ValueError(f"Duplicate {condition} row for sample_id {sample_id}")
        target = row.get("target")
        probability = row.get("probability_yes")
        if target not in (0, 1, False, True) or not isinstance(probability, (int, float)):
            raise ValueError(f"Invalid target/probability for {sample_id}")
        group_id = row.get("group_id")
        if not isinstance(group_id, str) or not group_id:
            raise ValueError(f"Missing group_id for {sample_id}")
        paired[sample_id][condition] = {
            "sample_id": sample_id,
            "target": int(target),
            "probability_yes": float(probability),
            "group_id": group_id,
            "candidate": row.get("candidate"),
            "clip_id": row.get("clip_id"),
        }

    if not paired:
        raise ValueError("No audio_only/video_only prediction rows found")
    output_rows: list[dict[str, Any]] = []
    for sample_id, conditions in paired.items():
        if set(conditions) != {LEFT, RIGHT}:
            raise ValueError(f"Missing paired model prediction for {sample_id}")
        audio = conditions[LEFT]
        video = conditions[RIGHT]
        if audio["target"] != video["target"] or audio["group_id"] != video["group_id"]:
            raise ValueError(f"Target or held-out group mismatch for {sample_id}")
        output_rows.append(
            {
                "candidate": audio["candidate"],
                "clip_id": audio["clip_id"],
                "condition": ENSEMBLE,
                "group_id": audio["group_id"],
                "probability_yes": (audio["probability_yes"] + video["probability_yes"]) / 2,
                "sample_id": sample_id,
                "target": audio["target"],
            }
        )
    output_rows.sort(key=lambda row: row["sample_id"])
    summary = {
        "condition": ENSEMBLE,
        "policy": (
            "arithmetic mean of audio_only and video_only probability_yes; "
            "fixed 0.5 weight each; threshold 0.5"
        ),
        "metrics": _metrics(output_rows),
    }
    return summary, output_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="Existing held-out predictions.jsonl")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    summary, rows = evaluate_ensemble(args.predictions)
    prediction_path = args.output_dir / "ensemble-predictions.jsonl"
    prediction_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8"
    )
    receipt = {
        "schema_version": 1,
        "input_predictions_sha256": sha256_file(args.predictions),
        "input_rows_used": len(rows) * 2,
        "prediction_rows": len(rows),
        **summary,
        "ensemble_predictions_sha256": sha256_file(prediction_path),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
