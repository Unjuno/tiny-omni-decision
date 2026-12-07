import pytest

from scripts.pretrained_reuse.extract_robocasa365_frozen_action_features import (
    CONTEXT_FRAMES,
    FUTURE_FRAMES,
    VIDEO_FRAMES,
    _history_frames,
    query_frames,
)


def test_query_frames_are_deterministic_and_leave_valid_future_targets():
    queries = query_frames(1000)

    assert queries == query_frames(1000)
    assert len(queries) == 3
    assert len(set(queries)) == 3
    assert all(query >= CONTEXT_FRAMES for query in queries)
    assert all(query + FUTURE_FRAMES < 1000 for query in queries)


def test_history_is_causal_and_has_fixed_frame_count():
    query = 100
    history = _history_frames(query)

    assert len(history) == VIDEO_FRAMES
    assert history[0] == query - CONTEXT_FRAMES
    assert history[-1] == query
    assert max(history) == query
    assert query + FUTURE_FRAMES not in history


def test_short_or_degenerate_episode_is_rejected():
    with pytest.raises(ValueError, match="too short"):
        query_frames(CONTEXT_FRAMES + FUTURE_FRAMES)
