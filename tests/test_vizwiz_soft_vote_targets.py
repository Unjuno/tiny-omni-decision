from __future__ import annotations

import numpy as np
import pytest

from tiny_omni_decision.vizwiz_crowd_targets import crowd_vote_metrics, soft_vote_targets


def test_soft_vote_targets_preserve_binary_option_order_and_fractional_consensus() -> None:
    targets = soft_vote_targets(np.asarray([10, 5, 0], dtype=np.int8))

    np.testing.assert_allclose(targets, [[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])
    assert targets.dtype == np.float32


@pytest.mark.parametrize(
    "votes",
    [np.asarray([11]), np.asarray([-1]), np.asarray([1.5]), np.asarray([[1, 2]])],
)
def test_soft_vote_targets_reject_invalid_counts(votes: np.ndarray) -> None:
    with pytest.raises(ValueError, match="vote counts"):
        soft_vote_targets(votes)


def test_crowd_vote_metrics_reward_probability_matching_observed_consensus() -> None:
    probabilities = np.asarray([[0.8, 0.2], [0.3, 0.7]], dtype=np.float64)
    votes = np.asarray([8, 3], dtype=np.int8)

    result = crowd_vote_metrics(probabilities, votes)

    assert result["crowd_vote_cross_entropy"] == pytest.approx(
        -(0.2 * np.log(0.2) + 0.8 * np.log(0.8) + 0.7 * np.log(0.7) + 0.3 * np.log(0.3))
        / 2
    )
    assert result["crowd_vote_brier"] == pytest.approx(0.0)
    assert result["mean_crowd_answerable_vote_fraction"] == pytest.approx(0.45)


def test_crowd_vote_metrics_reject_invalid_probabilities_or_votes() -> None:
    with pytest.raises(ValueError, match="invalid probabilities"):
        crowd_vote_metrics(np.asarray([[0.8, 0.3]]), np.asarray([2], dtype=np.int8))
    with pytest.raises(ValueError, match="vote counts"):
        crowd_vote_metrics(np.asarray([[0.8, 0.2]]), np.asarray([11], dtype=np.int8))
