import numpy as np
import pytest

from scripts.pretrained_reuse.audit_robocasa365_five_task_support import (
    summarize_targets,
)


def test_summarize_targets_counts_real_action_and_sparse_outcome_support():
    result = summarize_targets(
        actions=np.asarray([[0.0, 1.0], [1.0, 1.0], [-1.0, 1.0]]),
        rewards=np.asarray([0.0, 1.0, 0.0]),
        dones=np.asarray([False, False, True]),
    )

    assert result["frames"] == 3
    assert result["action_dimensions"] == 2
    assert result["nonconstant_action_dimensions"] == 1
    assert result["reward_nonzero_frames"] == 1
    assert result["terminal_frames"] == 1
    assert result["reward_values"] == {"0.0": 2, "1.0": 1}


@pytest.mark.parametrize(
    "actions,rewards,dones",
    [
        (np.empty((0, 2)), np.empty(0), np.empty(0)),
        (np.ones((2, 2)), np.ones(1), np.ones(2)),
        (np.asarray([[np.nan]]), np.zeros(1), np.zeros(1)),
    ],
)
def test_summarize_targets_rejects_bad_or_misaligned_targets(actions, rewards, dones):
    with pytest.raises(ValueError):
        summarize_targets(actions=actions, rewards=rewards, dones=dones)
