import pytest

from scripts.pretrained_reuse.prepare_robocasa_samples import sample_query_frames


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
