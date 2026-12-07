from __future__ import annotations

import numpy as np

from scripts.pretrained_reuse.audit_robocasa365_train_event_sampling import (
    _event_matrix,
    _greedy_event_queries,
)


def test_event_aware_queries_cover_distinct_train_action_events_deterministically():
    actions = np.zeros((100, 12), dtype=np.float32)
    actions[45, 0] = 0.25
    actions[55:, 4] = 1.0
    actions[60:, 11] = 1.0
    baseline = (20, 50, 79)

    first = _greedy_event_queries(actions, baseline)
    second = _greedy_event_queries(actions, baseline)

    assert first == second
    assert len(first) == 3
    targets = np.asarray(first) + 20
    assert _event_matrix(actions)[targets].any(axis=0).tolist() == [True, True, True]


def test_event_matrix_ignores_initial_frame_as_transition():
    actions = np.zeros((4, 12), dtype=np.float32)
    actions[:, 4] = 1.0
    actions[:, 11] = 1.0

    events = _event_matrix(actions)

    assert not events[0, 1]
    assert not events[0, 2]
    assert events[1:, 1].sum() == 0
    assert events[1:, 2].sum() == 0
