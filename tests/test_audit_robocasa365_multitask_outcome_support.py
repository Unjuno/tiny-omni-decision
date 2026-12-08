import pytest

from scripts.pretrained_reuse.audit_robocasa365_multitask_outcome_support import (
    summarize_episode,
)


def test_summarize_episode_counts_sparse_reward_and_final_done():
    result = summarize_episode([0.0, 0.0, 1.0], [False, False, True])

    assert result["frames"] == 3
    assert result["reward_positive_frames"] == 1
    assert result["reward_nonzero_frames"] == 1
    assert result["reward_sum"] == 1.0
    assert result["reward_value_counts"] == {"0.0": 2, "1.0": 1}
    assert result["done_true_frames"] == 1
    assert result["done_true_at_final_frame"] is True
    assert result["done_true_only_at_final_frame"] is True


def test_summarize_episode_detects_repeated_or_nonfinal_done():
    result = summarize_episode([0.0, -0.5, 0.0], [False, True, True])

    assert result["reward_negative_frames"] == 1
    assert result["done_true_frames"] == 2
    assert result["done_true_at_final_frame"] is True
    assert result["done_true_only_at_final_frame"] is False


@pytest.mark.parametrize(
    ("rewards", "done"),
    [([], []), ([0.0], []), ([float("nan")], [False]), ([0.0], [None])],
)
def test_summarize_episode_rejects_invalid_or_nonfinite_targets(rewards, done):
    with pytest.raises(ValueError):
        summarize_episode(rewards, done)
