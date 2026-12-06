from __future__ import annotations

import numpy as np
import pytest

from scripts.audit_robocasa_patha_data_quality import (
    ordered_id_sha256,
    summarize_split,
)


def test_ordered_id_hash_binds_order_and_line_termination() -> None:
    assert ordered_id_sha256(["a", "b"]) != ordered_id_sha256(["b", "a"])
    assert ordered_id_sha256(["a", "b"]) == ordered_id_sha256(["a", "b"])


def test_split_summary_reports_grouped_class_and_auxiliary_support() -> None:
    arrays = {
        "train_sample_ids": np.asarray(["a", "b", "c"]),
        "train_group_ids": np.asarray(["g1", "g1", "g2"]),
        "train_episode_ids": np.asarray([1, 1, 2]),
        "train_video_sha256": np.asarray(["v1", "v1", "v2"]),
        "train_task_texts": np.asarray(["task", "task", "task"]),
        "train_stage_targets": np.asarray([58, 59, 58]),
        "train_gripper_change_targets": np.asarray([0, 1, 0]),
    }
    summary = summarize_split(arrays, "train")
    assert summary["examples"] == 3
    assert summary["groups"] == 2
    assert summary["stage_supporting_groups"] == {"58": 2, "59": 1}
    assert summary["gripper_transition_counts"] == {"0": 2, "1": 1}
    assert summary["groups_with_positive_gripper_transitions"] == 1
    assert summary["examples_per_group_min_max"] == [1, 2]


def test_split_summary_fails_closed_on_duplicate_ids_or_misaligned_targets() -> None:
    arrays = {
        "train_sample_ids": np.asarray(["same", "same"]),
        "train_group_ids": np.asarray(["g", "g"]),
        "train_episode_ids": np.asarray([1, 1]),
        "train_video_sha256": np.asarray(["v", "v"]),
        "train_task_texts": np.asarray(["task", "task"]),
        "train_stage_targets": np.asarray([58, 58]),
        "train_gripper_change_targets": np.asarray([0, 0]),
    }
    with pytest.raises(ValueError, match="duplicate sample IDs"):
        summarize_split(arrays, "train")
    arrays["train_sample_ids"] = np.asarray(["a", "b"])
    arrays["train_stage_targets"] = np.asarray([58])
    with pytest.raises(ValueError, match="misaligned"):
        summarize_split(arrays, "train")
