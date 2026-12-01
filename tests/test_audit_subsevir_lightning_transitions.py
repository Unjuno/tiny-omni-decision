from __future__ import annotations

import numpy as np
import pytest

from scripts.pretrained_reuse.audit_subsevir_lightning_transitions import summarize_transitions


def test_transition_counts_and_group_rates_are_correct() -> None:
    previous = np.array([0, 0, 1, 1, 0], dtype=np.int8)
    target = np.array([0, 1, 0, 1, 0], dtype=np.int8)
    groups = ["g1", "g1", "g2", "g2", "g3"]
    events = ["e1", "e1", "e2", "e2", "e3"]

    result = summarize_transitions(previous, target, groups, events, seed=17, replicates=100)

    assert result["transition_counts_previous_to_target"] == {
        "0->0": 2,
        "0->1": 1,
        "1->0": 1,
        "1->1": 1,
    }
    assert result["groups_with_transition"] == {
        "0->0": 2,
        "0->1": 1,
        "1->0": 1,
        "1->1": 1,
    }
    assert result["events_with_transition"] == result["groups_with_transition"]
    assert result["persistence_rule_accuracy"] == pytest.approx(0.6)
    assert result["rates"]["changed"]["sample_weighted_rate"] == pytest.approx(0.4)
    assert result["rates"]["changed"]["macro_group_rate"] == pytest.approx(1 / 3)
    assert result["rates"]["changed"]["ci95_low"] <= 1 / 3
    assert result["rates"]["changed"]["ci95_high"] >= 1 / 3


@pytest.mark.parametrize(
    "previous,target,groups,events",
    [
        ([0, 1], [0], ["g1", "g2"], ["e1", "e2"]),
        ([0, 2], [0, 1], ["g1", "g2"], ["e1", "e2"]),
    ],
)
def test_transition_summary_rejects_bad_inputs(previous, target, groups, events) -> None:
    with pytest.raises(ValueError):
        summarize_transitions(
            np.asarray(previous), np.asarray(target), groups, events, seed=17, replicates=100
        )
