import pytest

from scripts.pretrained_reuse.evaluate_robocasa_target_task_transfer import (
    validate_transfer_rows,
)


def _row(sample_id, task, episode, scene):
    return {
        "sample_id": sample_id,
        "task": task,
        "episode_index": episode,
        "scene_group": scene,
        "split": "target",
    }


def test_target_sample_counts_are_kept_separate_by_task_and_scene():
    rows = [
        _row("coffee:0:60", "PrepareCoffee", 0, "layout=1;style=1"),
        _row("coffee:0:80", "PrepareCoffee", 0, "layout=1;style=1"),
        _row("dish:0:60", "LoadDishwasher", 0, "layout=1;style=1"),
    ]

    assert validate_transfer_rows(rows, 3) == {
        "LoadDishwasher": {"episode_count": 1, "scene_group_count": 1, "sample_count": 1},
        "PrepareCoffee": {"episode_count": 1, "scene_group_count": 1, "sample_count": 2},
    }


def test_transfer_rows_reject_duplicate_ids_and_non_target_examples():
    with pytest.raises(ValueError, match="not unique"):
        validate_transfer_rows(
            [
                _row("same", "PrepareCoffee", 0, "layout=1;style=1"),
                _row("same", "PrepareCoffee", 0, "layout=1;style=1"),
            ],
            2,
        )
    train_row = _row("coffee:0:60", "PrepareCoffee", 0, "layout=1;style=1")
    train_row["split"] = "train"
    with pytest.raises(ValueError, match="non-target"):
        validate_transfer_rows([train_row], 1)


def test_one_episode_cannot_cross_scene_group_ids():
    with pytest.raises(ValueError, match="crosses scene groups"):
        validate_transfer_rows(
            [
                _row("coffee:0:60", "PrepareCoffee", 0, "layout=1;style=1"),
                _row("coffee:0:80", "PrepareCoffee", 0, "layout=2;style=2"),
            ],
            2,
        )
