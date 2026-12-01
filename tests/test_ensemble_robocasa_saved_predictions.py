from __future__ import annotations

import pytest

from scripts.pretrained_reuse.ensemble_robocasa_saved_predictions import (
    ensemble_predictions,
    evaluate,
)


def _row(sample_id: str, action: float, stage_target: int | None) -> dict:
    return {
        "sample_id": sample_id,
        "action_prediction_normalized": [action],
        "action_prediction_raw": [action],
        "action_target_normalized": [0.0],
        "action_target_raw": [0.0],
        "future_state_prediction_normalized": [action],
        "future_state_target_normalized": [0.0],
        "stage_logits": [2.0, 0.0] if stage_target is not None else None,
        "stage_target": stage_target,
    }


def test_fixed_ensemble_averages_regression_outputs_and_stage_probabilities():
    left = [_row("a", 1.0, 0)]
    right = [_row("a", 3.0, 0)]

    result = ensemble_predictions(left, right)[0]

    assert result["action_prediction_normalized"] == [2.0]
    assert result["action_prediction_raw"] == [2.0]
    assert result["future_state_prediction_normalized"] == [2.0]
    assert sum(result["stage_probabilities"]) == pytest.approx(1.0)
    assert result["stage_probabilities"][0] == pytest.approx(0.88079708)


def test_saved_prediction_ensemble_checks_targets_and_order():
    left = [_row("a", 1.0, 0)]
    right = [_row("b", 3.0, 0)]

    with pytest.raises(ValueError, match="identity/order"):
        ensemble_predictions(left, right)

    right[0]["sample_id"] = "a"
    right[0]["action_target_raw"] = [1.0]
    with pytest.raises(ValueError, match="target mismatch"):
        ensemble_predictions(left, right)


def test_fixed_ensemble_evaluation_uses_grouped_validation_records():
    ids = ["coffee-a", "coffee-b", "dishwasher-c", "dishwasher-d"]
    left = [
        _row(sample_id, 0.2 + index * 0.1, 0 if index < 2 else -1)
        for index, sample_id in enumerate(ids)
    ]
    right = [
        _row(sample_id, 0.1 + index * 0.1, 0 if index < 2 else -1)
        for index, sample_id in enumerate(ids)
    ]
    records = [
        {
            "sample_id": sample_id,
            "scene_group": f"scene-{index % 2}",
            "task": "PrepareCoffee" if index < 2 else "PrepareDishwasher",
            "split": "validation",
        }
        for index, sample_id in enumerate(ids)
    ]

    report = evaluate(
        {"cross_attention_multitask": left, "late_fusion_multitask": right},
        records,
    )

    ensemble = report["metrics"]["equal_weight_ensemble"]
    assert ensemble["count"] == 4
    assert set(ensemble["normalized_action_mae_by_task"]) == {
        "PrepareCoffee",
        "PrepareDishwasher",
    }
    assert ensemble["stage_metrics"]["count"] == 2
    assert (
        report["metrics"]["paired_scene_bootstrap"]["late_fusion_multitask"]["replicates"] == 10_000
    )


def test_stage_ensemble_includes_supervised_rows_outside_legacy_coffee_task():
    ids = ["task-a-1", "task-b-1"]
    rows = [_row(sample_id, 0.2, index) for index, sample_id in enumerate(ids)]
    records = [
        {
            "sample_id": sample_id,
            "scene_group": f"scene-{index}",
            "task": task,
            "split": "validation",
        }
        for index, (sample_id, task) in enumerate(
            zip(ids, ["NavigateKitchen", "StirVegetables"], strict=True)
        )
    ]

    report = evaluate(
        {"cross_attention_multitask": rows, "late_fusion_multitask": rows},
        records,
    )

    ensemble = report["metrics"]["equal_weight_ensemble"]
    assert ensemble["stage_metrics"]["count"] == 2
    assert set(ensemble["stage_metrics_by_task"]) == {"NavigateKitchen", "StirVegetables"}
