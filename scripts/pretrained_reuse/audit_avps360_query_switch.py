"""Audit question-conditioned sector switching on saved AVPS-360 TRAIN OOF predictions."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

EXAMPLES_SHA256 = "1f6d0dfc6288066d42106a933e57fd0bacef3145fce4b86b932f6531605b69b1"
PREDICTIONS_SHA256 = "d432e00ceb1ae8f4393761084cabb8807f50f886ebffd4272be3fdb147f6fb56"
PRIMARY_ARMS = {"audio_only", "video_only", "audio_video"}
ALLOWED_ARMS = PRIMARY_ARMS | {"audio_video_audio_shuffled", "audio_video_video_shuffled"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def summarize(
    examples: list[dict[str, Any]], predictions: list[dict[str, Any]]
) -> dict[str, Any]:
    """Summarize paired query changes without fitting or selecting a model."""
    example_by_id: dict[str, dict[str, Any]] = {}
    windows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in examples:
        example_id = row.get("id")
        window_id = row.get("window_id")
        if not isinstance(example_id, str) or not isinstance(window_id, str):
            raise ValueError("each TRAIN example needs a string id and window_id")
        if row.get("source_split") != "train":
            raise ValueError("only source-TRAIN examples are allowed")
        if example_id in example_by_id:
            raise ValueError(f"duplicate example id: {example_id}")
        target = row.get("target_probabilities")
        if not isinstance(target, list) or not target:
            raise ValueError(f"missing target probabilities for {example_id}")
        if any(not isinstance(value, (int, float)) or value < 0 for value in target):
            raise ValueError(f"invalid target probabilities for {example_id}")
        example_by_id[example_id] = row
        windows[window_id].append(row)

    prediction_by_arm: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in predictions:
        arm = row.get("arm")
        example_id = row.get("example_id")
        if arm not in ALLOWED_ARMS or not isinstance(example_id, str):
            raise ValueError("unexpected prediction arm or missing example_id")
        if example_id not in example_by_id:
            raise ValueError(f"prediction has no matching TRAIN example: {example_id}")
        if example_id in prediction_by_arm[arm]:
            raise ValueError(f"duplicate prediction for {arm}/{example_id}")
        probs = row.get("predicted_probabilities")
        target = row.get("target_probabilities")
        target_size = len(example_by_id[example_id]["target_probabilities"])
        if not isinstance(probs, list) or len(probs) != target_size:
            raise ValueError(f"probability shape mismatch for {arm}/{example_id}")
        if any(
            not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
            for value in probs
        ):
            raise ValueError(f"invalid probabilities for {arm}/{example_id}")
        if not math.isclose(sum(probs), 1.0, rel_tol=1e-5, abs_tol=1e-5):
            raise ValueError(f"probabilities do not sum to one for {arm}/{example_id}")
        if target != example_by_id[example_id]["target_probabilities"]:
            raise ValueError(f"saved target differs from TRAIN corpus for {arm}/{example_id}")
        prediction_by_arm[arm][example_id] = row

    has_primary_arms = PRIMARY_ARMS.issubset(prediction_by_arm)
    has_only_allowed_arms = set(prediction_by_arm).issubset(ALLOWED_ARMS)
    if not has_primary_arms or not has_only_allowed_arms:
        raise ValueError("saved predictions are missing primary arms or contain unknown arms")
    expected_ids = set(example_by_id)
    for arm, rows in prediction_by_arm.items():
        if set(rows) != expected_ids:
            raise ValueError(f"{arm} prediction IDs do not exactly cover TRAIN examples")

    all_pairs: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    mode_disjoint_pairs: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    support_disjoint_pairs: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    for window_id, rows in windows.items():
        for left, right in itertools.combinations(rows, 2):
            all_pairs.append((window_id, left, right))
            left_support = {
                i for i, value in enumerate(left["target_probabilities"]) if value > 0
            }
            right_support = {
                i for i, value in enumerate(right["target_probabilities"]) if value > 0
            }
            left_target = left["target_probabilities"]
            right_target = right["target_probabilities"]
            left_max = max(left_target)
            right_max = max(right_target)
            left_modes = {
                i
                for i, value in enumerate(left_target)
                if math.isclose(value, left_max, abs_tol=1e-8)
            }
            right_modes = {
                i
                for i, value in enumerate(right_target)
                if math.isclose(value, right_max, abs_tol=1e-8)
            }
            if left_modes.isdisjoint(right_modes):
                mode_disjoint_pairs.append((window_id, left, right))
            if left_support.isdisjoint(right_support):
                support_disjoint_pairs.append((window_id, left, right))

    arm_results: dict[str, dict[str, Any]] = {}
    for arm in sorted(PRIMARY_ARMS):
        changed = both_modes_correct = either_mode_correct = 0
        by_room: dict[str, dict[str, int]] = defaultdict(lambda: {"pairs": 0, "both_correct": 0})
        for _, left, right in mode_disjoint_pairs:
            left_pred = prediction_by_arm[arm][left["id"]]["predicted_probabilities"]
            right_pred = prediction_by_arm[arm][right["id"]]["predicted_probabilities"]
            left_choice = max(range(len(left_pred)), key=left_pred.__getitem__)
            right_choice = max(range(len(right_pred)), key=right_pred.__getitem__)
            changed += left_choice != right_choice
            left_target = left["target_probabilities"]
            right_target = right["target_probabilities"]
            left_modes = {
                i for i, value in enumerate(left_target)
                if math.isclose(value, max(left_target), abs_tol=1e-8)
            }
            right_modes = {
                i for i, value in enumerate(right_target)
                if math.isclose(value, max(right_target), abs_tol=1e-8)
            }
            left_ok = left_choice in left_modes
            right_ok = right_choice in right_modes
            both_modes_correct += left_ok and right_ok
            either_mode_correct += left_ok or right_ok
            room = left.get("room")
            if room != right.get("room"):
                raise ValueError("one window contains examples from different rooms")
            by_room[room]["pairs"] += 1
            by_room[room]["both_correct"] += left_ok and right_ok
        support_both_correct = 0
        for _, left, right in support_disjoint_pairs:
            left_probs = prediction_by_arm[arm][left["id"]]["predicted_probabilities"]
            right_probs = prediction_by_arm[arm][right["id"]]["predicted_probabilities"]
            left_choice = max(range(len(left_probs)), key=left_probs.__getitem__)
            right_choice = max(range(len(right_probs)), key=right_probs.__getitem__)
            support_both_correct += (
                left["target_probabilities"][left_choice] > 0
                and right["target_probabilities"][right_choice] > 0
            )
        arm_results[arm] = {
            "prediction_changed_on_disjoint_mode_pairs": changed,
            "prediction_change_rate_on_disjoint_mode_pairs": (
                changed / len(mode_disjoint_pairs) if mode_disjoint_pairs else None
            ),
            "both_queries_top1_mode_correct_pairs": both_modes_correct,
            "both_correct_rate_on_disjoint_mode_pairs": (
                both_modes_correct / len(mode_disjoint_pairs) if mode_disjoint_pairs else None
            ),
            "at_least_one_query_top1_mode_correct_pairs": either_mode_correct,
            "both_queries_in_target_support_pairs_on_support_disjoint_subset": support_both_correct,
            "per_room": dict(sorted(by_room.items())),
        }

    multi_query_windows = sum(len(rows) > 1 for rows in windows.values())
    return {
        "schema_version": 1,
        "scope": "source-TRAIN out-of-fold saved predictions; descriptive diagnostic only",
        "examples": len(example_by_id),
        "unique_windows": len(windows),
        "windows_with_multiple_queries": multi_query_windows,
        "all_within_window_query_pairs": len(all_pairs),
        "pairs_with_disjoint_target_mode_sets": len(mode_disjoint_pairs),
        "pairs_with_disjoint_target_support": len(support_disjoint_pairs),
        "arms": arm_results,
        "limits": [
            "OOF predictions are development evidence, not blind evaluation.",
            "Query pairs from one five-second window and recording are correlated.",
            "Targets are visible-person mask-sector distributions for a narrow source-to-region",
            "task.",
            "No fitting, calibration, checkpoint selection, or label modification occurred.",
        ],
    }


def audit_files(examples_path: Path, predictions_path: Path) -> dict[str, Any]:
    examples_hash = _sha256(examples_path)
    predictions_hash = _sha256(predictions_path)
    if examples_hash != EXAMPLES_SHA256 or predictions_hash != PREDICTIONS_SHA256:
        raise ValueError("input hash does not match the frozen AVPS-360 artifacts")
    result = summarize(_read_jsonl(examples_path), _read_jsonl(predictions_path))
    result["inputs"] = {
        "examples_sha256": examples_hash,
        "oof_predictions_sha256": predictions_hash,
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit_files(args.examples, args.predictions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
