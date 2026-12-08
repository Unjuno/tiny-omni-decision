"""Describe whether the AVPS-360 Path A target requires paired audio.

This is a post-hoc, source-TRAIN-only audit of immutable corpus rows and saved
out-of-fold predictions. It does not fit a model or inspect evaluation data.
"""

import argparse
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

CORPUS_SHA256 = "1f6d0dfc6288066d42106a933e57fd0bacef3145fce4b86b932f6531605b69b1"
PREDICTIONS_SHA256 = "d432e00ceb1ae8f4393761084cabb8807f50f886ebffd4272be3fdb147f6fb56"
ARMS = (
    "audio_only",
    "video_only",
    "audio_video",
    "audio_video_audio_shuffled",
    "audio_video_video_shuffled",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path: Path, expected_sha256: str) -> list[dict[str, Any]]:
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(f"input hash mismatch for {path}: {actual}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"expected non-empty JSON object rows in {path}")
    return rows


def _validate_and_index(
    examples: list[dict[str, Any]], predictions: list[dict[str, Any]]
) -> dict[str, dict[str, list[float]]]:
    by_id = {row.get("id"): row for row in examples}
    if None in by_id or len(by_id) != len(examples):
        raise ValueError("corpus has a missing or duplicate example id")
    if any(row.get("source_split") != "train" for row in examples):
        raise ValueError("this audit accepts source-TRAIN corpus rows only")

    indexed: dict[str, dict[str, list[float]]] = {}
    for row in predictions:
        example_id = row.get("example_id")
        arm = row.get("arm")
        if example_id not in by_id or arm not in ARMS:
            raise ValueError("prediction id or arm is outside the pinned corpus contract")
        arms = indexed.setdefault(example_id, {})
        if arm in arms:
            raise ValueError(f"duplicate prediction for {example_id}/{arm}")
        target = row.get("target_probabilities")
        expected_target = by_id[example_id].get("target_probabilities")
        if target != expected_target:
            raise ValueError(f"saved target mismatch for {example_id}")
        probabilities = row.get("predicted_probabilities")
        if not isinstance(probabilities, list) or len(probabilities) != len(expected_target):
            raise ValueError(f"invalid probability vector for {example_id}/{arm}")
        if any(not math.isfinite(value) or value < 0 for value in probabilities):
            raise ValueError(f"non-finite or negative probability for {example_id}/{arm}")
        if not math.isclose(sum(probabilities), 1.0, rel_tol=1e-5, abs_tol=1e-6):
            raise ValueError(f"probabilities do not sum to one for {example_id}/{arm}")
        arms[arm] = probabilities

    if set(indexed) != set(by_id) or any(set(row) != set(ARMS) for row in indexed.values()):
        raise ValueError("saved predictions do not cover every corpus example and arm")
    return indexed


def _metrics(
    examples: list[dict[str, Any]],
    prediction_index: dict[str, dict[str, list[float]]],
    arm: str,
) -> dict[str, float | int]:
    if not examples:
        return {"n": 0}
    expected_occupancy = 0.0
    mode_correct = 0
    nll = 0.0
    brier = 0.0
    for example in examples:
        target = example["target_probabilities"]
        probabilities = prediction_index[example["id"]][arm]
        prediction = max(range(len(probabilities)), key=probabilities.__getitem__)
        mode = max(range(len(target)), key=target.__getitem__)
        mode_correct += prediction == mode
        expected_occupancy += target[prediction]
        nll -= sum(
            target_value * math.log(max(probability, 1e-12))
            for target_value, probability in zip(target, probabilities, strict=True)
        )
        brier += sum(
            (target_value - probability) ** 2
            for target_value, probability in zip(target, probabilities, strict=True)
        )
    count = len(examples)
    return {
        "n": count,
        "top1_mode_accuracy": mode_correct / count,
        "expected_target_occupancy": expected_occupancy / count,
        "soft_target_nll": nll / count,
        "soft_target_brier": brier / count,
    }


def _percentile(sorted_values: list[float], probability: float) -> float:
    position = (len(sorted_values) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def _room_bootstrap_delta(
    examples: list[dict[str, Any]],
    prediction_index: dict[str, dict[str, list[float]]],
    first_arm: str,
    second_arm: str,
    replicates: int = 5000,
    seed: int = 1700,
) -> dict[str, Any]:
    rooms = sorted({row["room"] for row in examples})
    by_room = {room: [row for row in examples if row["room"] == room] for room in rooms}
    if len(rooms) < 2:
        return {"groups": len(rooms), "status": "INSUFFICIENT_GROUPS"}
    rng = random.Random(seed)
    deltas = []
    for _ in range(replicates):
        sampled_rooms = [rng.choice(rooms) for _ in rooms]
        totals = [0.0, 0.0]
        count = 0
        for room in sampled_rooms:
            for row in by_room[room]:
                target = row["target_probabilities"]
                for arm_index, arm in enumerate((first_arm, second_arm)):
                    probabilities = prediction_index[row["id"]][arm]
                    choice = max(range(len(probabilities)), key=probabilities.__getitem__)
                    totals[arm_index] += target[choice]
                count += 1
        deltas.append(totals[0] / count - totals[1] / count)
    deltas.sort()
    return {
        "groups": len(rooms),
        "replicates": replicates,
        "seed": seed,
        "contrast": f"{first_arm}_minus_{second_arm}",
        "percentile_95_interval": [
            _percentile(deltas, 0.025),
            _percentile(deltas, 0.975),
        ],
        "interpretation": "exploratory cluster bootstrap; six-room development evidence only",
    }


def analyze(examples: list[dict[str, Any]], predictions: list[dict[str, Any]]) -> dict[str, Any]:
    prediction_index = _validate_and_index(examples, predictions)
    strata = {
        "single_class_source_track": [row for row in examples if row["source_track_count"] == 1],
        "multiple_class_source_tracks": [row for row in examples if row["source_track_count"] > 1],
        "one_visible_target_frame": [row for row in examples if row["visible_target_frames"] == 1],
        "two_to_four_visible_target_frames": [
            row for row in examples if 2 <= row["visible_target_frames"] <= 4
        ],
        "five_or_more_visible_target_frames": [
            row for row in examples if row["visible_target_frames"] >= 5
        ],
    }
    return {
        "schema_version": 1,
        "scope": "descriptive post-hoc source-TRAIN OOF data-quality audit; no model fitting",
        "examples": len(examples),
        "unique_windows": len({row["window_id"] for row in examples}),
        "recordings": len({row["recording"] for row in examples}),
        "rooms": len({row["room"] for row in examples}),
        "source_track_count_distribution": dict(sorted(Counter(
            str(row["source_track_count"]) for row in examples
        ).items())),
        "visible_target_frames_distribution": dict(sorted(Counter(
            str(row["visible_target_frames"]) for row in examples
        ).items(), key=lambda item: int(item[0]))),
        "target_support_size_distribution": dict(sorted(Counter(
            str(sum(value > 0 for value in row["target_probabilities"])) for row in examples
        ).items(), key=lambda item: int(item[0]))),
        "examples_with_unlocalized_active_frames": sum(
            row["unlocalized_active_frames"] > 0 for row in examples
        ),
        "strata": {
            name: {
                "n": len(rows),
                "rooms": len({row["room"] for row in rows}),
                "metrics": {arm: _metrics(rows, prediction_index, arm) for arm in ARMS},
            }
            for name, rows in strata.items()
        },
        "multiple_source_room_bootstrap": {
            "fusion_minus_video": _room_bootstrap_delta(
                strata["multiple_class_source_tracks"],
                prediction_index,
                "audio_video",
                "video_only",
            ),
            "fusion_minus_audio_shuffled": _room_bootstrap_delta(
                strata["multiple_class_source_tracks"],
                prediction_index,
                "audio_video",
                "audio_video_audio_shuffled",
            ),
        },
        "limitations": [
            "source-TRAIN grouped OOF diagnostics reuse the six development rooms",
            "strata are correlated and are not independent validation estimates",
            "target aggregation and track counts are derived from the existing corpus builder",
            "no new architecture, modality, or data quality is validated by this audit",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    examples = load_jsonl(args.examples, CORPUS_SHA256)
    predictions = load_jsonl(args.predictions, PREDICTIONS_SHA256)
    report = analyze(examples, predictions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "examples": report["examples"]}))


if __name__ == "__main__":
    main()
