import hashlib
import json

import numpy as np
import pytest

import scripts.pretrained_reuse.audit_robocasa_pretrain_action_labels as audit_module
from scripts.pretrained_reuse.audit_robocasa_pretrain_action_labels import (
    action_dimension_groups,
    audit,
    summarize_action_matrix,
    summarize_episode,
)


def test_action_dimension_groups_requires_complete_nonoverlapping_ranges():
    actual = action_dimension_groups(
        {
            "action": {
                "base_motion": {"start": 0, "end": 4},
                "control_mode": {"start": 4, "end": 5},
                "end_effector_position": {"start": 5, "end": 8},
                "end_effector_rotation": {"start": 8, "end": 11},
                "gripper_close": {"start": 11, "end": 12},
            }
        }
    )
    assert actual == [
        "base_motion",
        "base_motion",
        "base_motion",
        "base_motion",
        "control_mode",
        "end_effector_position",
        "end_effector_position",
        "end_effector_position",
        "end_effector_rotation",
        "end_effector_rotation",
        "end_effector_rotation",
        "gripper_close",
    ]
    with pytest.raises(ValueError, match="cover all 12"):
        action_dimension_groups({"action": {"partial": {"start": 0, "end": 11}}})


def test_summarize_action_matrix_reports_degenerate_channels_without_dropping_rows():
    actions = np.zeros((4, 12), dtype=np.float64)
    actions[:, 4] = [1.0, -1.0, 1.0, -1.0]
    actions[:, 5] = [0.0, 0.5, 1.0, -0.5]
    actions[:, 11] = [1.0, 1.0, -1.0, -1.0]
    result = summarize_action_matrix(actions)
    assert result["rows"] == 4
    assert result["unique_full_vectors_exact"] == 4
    assert result["dimensions"][3]["unique_values_exact"] == 1
    assert result["dimensions"][3]["zero_fraction_abs_le_1e_7"] == 1.0
    assert result["dimensions"][4]["saturated_fraction_abs_ge_0_999"] == 1.0
    assert result["dimensions"][4]["value_counts_exact"] == {"-1.0": 2, "1.0": 2}
    assert result["dimensions"][11]["adjacent_change_count"] == 1


def test_summarize_action_matrix_rejects_nonfinite_values():
    actions = np.zeros((2, 12), dtype=np.float64)
    actions[1, 2] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        summarize_action_matrix(actions)


def test_summarize_episode_uses_training_sampler_indices_and_counts_stage_transitions():
    actions = np.arange(120 * 12, dtype=np.float64).reshape(120, 12)
    rows = {
        "episode_index": [7] * 120,
        "frame_index": list(range(120)),
        "action": actions.tolist(),
        "annotation.human.task_description": [3] * 120,
        "annotation.human.subtask_stage": [0] * 80 + [1] * 40,
    }
    result = summarize_episode(rows)
    assert result["episode_index"] == 7
    assert result["actions_sampled_1hz"].shape == (2, 12)
    assert np.array_equal(result["actions_sampled_1hz"], actions[[60, 80]])
    assert result["stage"]["transition_count"] == 1
    assert result["stage"]["sampled_query_label_count"] == 2


def test_audit_reads_only_train_parquet_and_counts_validation_from_manifest(tmp_path, monkeypatch):
    archive_path = tmp_path / "fake.tar"
    archive_path.write_bytes(b"immutable archive fixture")
    manifest_path = tmp_path / "split.json"
    manifest_path.write_text(
        json.dumps(
            {
                "source_repository_revision": audit_module.EXPECTED_SOURCE_REVISION,
                "split_hash": "fixed",
                "archive_receipts": [
                    {
                        "task": "task",
                        "sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest(),
                    }
                ],
                "episodes": [
                    {
                        "task": "task",
                        "episode_index": 1,
                        "scene_group": "train-scene",
                        "split": "train",
                    },
                    {
                        "task": "task",
                        "episode_index": 2,
                        "scene_group": "validation-scene",
                        "split": "validation",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    read_episode_ids = []

    class FakeArchive:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    def fake_load_table(_archive, _task, episode_index):
        read_episode_ids.append(episode_index)
        return {
            "episode_index": [episode_index] * 120,
            "frame_index": list(range(120)),
            "action": np.zeros((120, 12)).tolist(),
            "annotation.human.task_description": [3] * 120,
        }

    monkeypatch.setattr(audit_module.tarfile, "open", lambda *_args, **_kwargs: FakeArchive())
    monkeypatch.setattr(
        audit_module,
        "_load_action_dimension_groups",
        lambda _archive: (["field"] * 12, "0" * 64),
    )
    monkeypatch.setattr(audit_module, "_load_table", fake_load_table)

    result = audit(manifest_path, {"task": archive_path})

    assert read_episode_ids == [1]
    assert result["tasks"]["task"]["train_episodes"] == 1
    assert result["tasks"]["task"]["validation_episodes_from_frozen_split_manifest_only"] == 1
    assert result["sealed_audit_accessed"] is False
