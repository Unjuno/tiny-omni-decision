import math

import pytest

from scripts.audit_jcommonsense_morality_data import Example
from scripts.evaluate_jcommonsense_majority_baseline import (
    classification_metrics,
    evaluate_majority,
)


def ex(label: int) -> Example:
    return {"text": f"row {label}", "label": label}


def test_majority_baseline_uses_training_prior_only() -> None:
    examples = [ex(0), ex(0), ex(1), ex(0), ex(1)]
    split = {
        "source_train_sha256": "pinned",
        "train_indices": [0, 1, 2],
        "validation_indices": [3, 4],
    }
    result = evaluate_majority(examples, split)
    assert result["predicted_class"] == 0
    assert result["probabilities_class_0_then_1"] == pytest.approx([2 / 3, 1 / 3])
    assert result["metrics"]["accuracy"] == pytest.approx(0.5)


def test_baseline_rejects_incomplete_or_overlapping_split_indices() -> None:
    examples = [ex(0), ex(1), ex(0), ex(1)]
    with pytest.raises(ValueError, match="partition every source row"):
        evaluate_majority(
            examples,
            {
                "source_train_sha256": "pinned",
                "train_indices": [0, 1],
                "validation_indices": [2],
            },
        )


def test_metric_implementation_handles_probability_calibration() -> None:
    metrics = classification_metrics([[0.75, 0.25], [0.25, 0.75]], [0, 0])
    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["nll"] == pytest.approx(-0.5 * (math.log(0.75) + math.log(0.25)))
    assert metrics["brier"] == pytest.approx(0.625)
    assert metrics["ece_15"] == pytest.approx(0.25)
