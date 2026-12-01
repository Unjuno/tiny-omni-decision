from __future__ import annotations

import numpy as np
import pytest

from scripts.pretrained_reuse.audit_robocasa_action_option_task_semantics import (
    summarize_action_options,
)


def _row(task: str, episode: int, split: str = "train"):
    return {"task": task, "episode_index": episode, "scene_group": f"s{episode}", "split": split}


def test_fixed_end_effector_y_label_exposes_task_specific_constant_shortcut():
    rows = [_row("navigate", i) for i in range(4)] + [_row("manipulate", i + 4) for i in range(4)]
    actions = np.zeros((len(rows), 12), dtype=np.float32)
    actions[:4, 0] = 0.5  # Navigate on base_motion; end-effector Y remains neutral.
    actions[4:, 6] = [-0.5, -0.4, 0.4, 0.5]

    summary = summarize_action_options(rows, actions)

    assert summary["per_task"]["navigate"]["option_counts"] == {
        "negative_y": 0,
        "neutral_y": 4,
        "positive_y": 0,
    }
    assert summary["per_task"]["navigate"]["majority_option_accuracy"] == 1.0
    assert summary["per_task"]["navigate"]["active_action_dimension_fraction"][0] == 1.0


def test_refuses_validation_rows_and_bad_target_shapes():
    row = _row("task", 1, split="validation")
    with pytest.raises(ValueError, match="only train"):
        summarize_action_options([row], np.zeros((1, 12), dtype=np.float32))
    with pytest.raises(ValueError, match=r"finite \[rows,12\]"):
        summarize_action_options([_row("task", 1)], np.zeros((1, 11), dtype=np.float32))
