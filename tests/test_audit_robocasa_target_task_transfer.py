import pytest

from scripts.pretrained_reuse.audit_robocasa_target_task_transfer import (
    publisher_count_diagnostic,
    require_source_scene_disjoint,
    validate_episode_roster,
    validate_instruction_alignment,
    validate_timestamps_20hz,
)


def test_target_episode_roster_must_be_unique_and_contiguous():
    validate_episode_roster([0, 1, 2], "PrepareCoffee")
    with pytest.raises(ValueError, match="unique and contiguous"):
        validate_episode_roster([0, 1, 1], "PrepareCoffee")
    with pytest.raises(ValueError, match="unique and contiguous"):
        validate_episode_roster([0, 2, 3], "PrepareCoffee")


def test_target_scene_groups_must_be_disjoint_from_pretraining():
    require_source_scene_disjoint({(20, 2), (21, 3)}, {(1, 1), (2, 2)}, "LoadDishwasher")
    with pytest.raises(ValueError, match="target/source scene overlap"):
        require_source_scene_disjoint({(1, 1), (21, 3)}, {(1, 1), (2, 2)}, "LoadDishwasher")


def test_publisher_episode_count_difference_is_reported_without_filtering():
    assert publisher_count_diagnostic(514) == {
        "episode_count": 514,
        "publisher_described_episode_count": 500,
        "publisher_count_deviation": 14,
    }


def test_episode_task_text_matches_the_instruction_supplied_to_the_model():
    validate_instruction_alignment(
        "Load the dishwasher.", "Load the dishwasher.", "LoadDishwasher", 4
    )
    with pytest.raises(ValueError, match="instruction mismatch"):
        validate_instruction_alignment(
            "Load the dishwasher.", "Pick up the cup.", "LoadDishwasher", 4
        )


def test_timestamp_series_must_match_contiguous_20hz_frames():
    import numpy as np

    validate_timestamps_20hz(np.array([0.0, 0.05, 0.1]), 3, "PrepareCoffee", 0)
    with pytest.raises(ValueError, match="contiguous 20 Hz"):
        validate_timestamps_20hz(np.array([0.0, 0.05, 0.2]), 3, "PrepareCoffee", 0)
