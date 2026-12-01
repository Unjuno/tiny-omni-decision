import pytest

from scripts.pretrained_reuse.prepare_robocasa_samples import (
    resolve_stage_label,
    sample_query_frames,
)


def test_temporal_windows_are_causal_and_inside_episode():
    assert sample_query_frames(80) == []
    assert sample_query_frames(81) == [(60, (0, 20, 40, 60), 80)]
    assert sample_query_frames(121) == [
        (60, (0, 20, 40, 60), 80),
        (80, (20, 40, 60, 80), 100),
        (100, (40, 60, 80, 100), 120),
    ]


def test_temporal_window_rejects_negative_length():
    with pytest.raises(ValueError, match="cannot be negative"):
        sample_query_frames(-1)


def test_stage_labels_can_be_disabled_for_task_local_id_namespaces():
    shared_id_names = {}
    first = resolve_stage_label(
        [10], [10], 0, {10: "coffee stage"}, shared_id_names, enabled=False
    )
    second = resolve_stage_label(
        [10], [10], 0, {10: "dishwasher stage"}, shared_id_names, enabled=False
    )
    assert first == (None, None)
    assert second == (None, None)
    assert shared_id_names == {}


def test_stage_id_collision_remains_an_error_when_labels_are_enabled():
    names = {10: "coffee stage"}
    with pytest.raises(ValueError, match="stage ID collision"):
        resolve_stage_label([10], None, 0, {10: "dishwasher stage"}, names, enabled=True)
