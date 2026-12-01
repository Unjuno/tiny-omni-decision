from __future__ import annotations

import numpy as np
import pytest

from scripts.pretrained_reuse.audit_subsevir_label_horizon_support import (
    select_same_event_pairs,
    summarize_horizon,
)


def test_horizon_summary_reports_persistence_and_group_bootstrap() -> None:
    previous = np.array([0, 0, 1, 1], dtype=np.int8)
    future = np.array([0, 1, 0, 1], dtype=np.int8)
    groups = ["g1", "g1", "g2", "g2"]
    events = ["e1", "e1", "e2", "e2"]

    result = summarize_horizon(
        previous,
        future,
        groups,
        events,
        horizon_frames=3,
        seed=17,
        replicates=100,
    )

    assert result["nominal_minutes"] == 15
    assert result["samples"] == 4
    assert result["unique_source_groups"] == 2
    assert result["transition_counts"] == {
        "0->0": 1,
        "0->1": 1,
        "1->0": 1,
        "1->1": 1,
    }
    assert result["persistence_rule_accuracy"] == pytest.approx(0.5)
    assert result["changed_rate"]["macro_group"] == pytest.approx(0.5)
    assert result["changed_rate"]["group_bootstrap_95_ci"][0] <= 0.5
    assert result["changed_rate"]["group_bootstrap_95_ci"][1] >= 0.5


def test_horizon_summary_rejects_bad_labels_and_empty_input() -> None:
    with pytest.raises(ValueError, match="same nonzero length"):
        summarize_horizon(
            np.array([], dtype=np.int8),
            np.array([], dtype=np.int8),
            [],
            [],
            horizon_frames=1,
            seed=17,
            replicates=10,
        )
    with pytest.raises(ValueError, match="binary"):
        summarize_horizon(
            np.array([0]),
            np.array([2]),
            ["g1"],
            ["e1"],
            horizon_frames=1,
            seed=17,
            replicates=10,
        )


def test_same_event_filter_rejects_cross_event_future_rows() -> None:
    records = [("e1", 10, "g1"), ("e2", 20, "g2")]
    id_lookup = {9: "e1", 12: "e1", 19: "e2", 22: "e3"}

    assert select_same_event_pairs(records, id_lookup, horizon_frames=3) == [("e1", 10, "g1")]
