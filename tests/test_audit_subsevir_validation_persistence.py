from __future__ import annotations

import numpy as np
import pytest

from scripts.pretrained_reuse.audit_subsevir_validation_persistence import summarize_predictions


def test_transition_strata_compare_predictions_to_persistence_by_group() -> None:
    previous = np.array([0, 0, 1, 1], dtype=np.int8)
    target = np.array([0, 1, 0, 1], dtype=np.int8)
    groups = ["g1", "g1", "g2", "g2"]
    predictions = {"model": np.array([0, 1, 0, 0], dtype=np.int8)}

    result = summarize_predictions(previous, target, groups, predictions, seed=17, replicates=100)

    assert result["samples"] == 4
    assert result["source_groups"] == 2
    assert result["persistence_rule_accuracy"] == pytest.approx(0.5)
    assert result["transition_support"]["0->1"] == {"samples": 1, "groups": 1}
    model = result["models"]["model"]
    assert model["accuracy"] == pytest.approx(0.75)
    assert model["accuracy_on_changed_targets"] == pytest.approx(1.0)
    assert model["accuracy_by_transition"]["1->0"] == pytest.approx(1.0)
    assert (
        model["paired_group_bootstrap_model_minus_persistence"]["changed"]["mean_difference"] == 1
    )


def test_transition_summary_rejects_nonbinary_predictions() -> None:
    with pytest.raises(ValueError, match="binary"):
        summarize_predictions(
            np.array([0, 1]),
            np.array([0, 1]),
            ["g1", "g2"],
            {"model": np.array([0, 2])},
            replicates=10,
        )
