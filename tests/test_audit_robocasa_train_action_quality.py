import pytest

from scripts.pretrained_reuse.audit_robocasa_train_action_quality import (
    _parquet_paths,
    select_train_episode_rows,
    summarize_action_modes,
    summarize_matrix,
)


def _row(task: str, episode: int, group_id: str, path: str | None = None):
    return {
        "task": task,
        "episode_index": episode,
        "group_id": group_id,
        "source_path": path
        or f"pretrain/composite/{task}/20250714/lerobot/extras/episode_{episode:06d}/ep_meta.json",
    }


def test_select_train_rows_filters_validation_and_other_tasks():
    rows = [
        _row("DryDishes", 0, "1:1"),
        _row("DryDishes", 1, "2:2"),
        _row("OpenDishwasher", 2, "3:3"),
    ]
    selected = select_train_episode_rows(rows, {"1:1"}, {"2:2"}, task="DryDishes")
    assert [row["episode_index"] for row in selected] == [0]


def test_select_train_rows_excludes_unassigned_prior_groups():
    rows = [_row("DryDishes", 0, "1:1"), _row("DryDishes", 1, "2:2")]
    selected = select_train_episode_rows(rows, {"1:1"}, set(), task="DryDishes")
    assert [row["episode_index"] for row in selected] == [0]


def test_select_train_rows_fails_closed_on_target_source():
    row = _row("DryDishes", 0, "1:1", "target/composite/DryDishes/episode_000000/ep_meta.json")
    with pytest.raises(ValueError, match="only the frozen composite PRETRAIN"):
        select_train_episode_rows([row], {"1:1"}, set(), task="DryDishes")


def test_parquet_path_index_requires_pinned_pretrain_files():
    inventory = {
        "revision": "522e4ffa3bb9d9729f79b241c65fc9e589f2659c",
        "data_dirs": [
            {
                "children": [
                    {
                        "type": "file",
                        "path": (
                            "pretrain/composite/DryDishes/20250714/lerobot/data/chunk-000/"
                            "episode_000000.parquet"
                        ),
                        "size": 123,
                    },
                    {
                        "type": "file",
                        "path": "target/composite/DryDishes/episode_000001.parquet",
                        "size": 456,
                    },
                ]
            }
        ],
    }
    assert _parquet_paths(inventory, task="DryDishes") == {
        0: (
            "pretrain/composite/DryDishes/20250714/lerobot/data/chunk-000/episode_000000.parquet",
            123,
        )
    }


def test_matrix_summary_tracks_missing_and_constant_dimensions():
    result = summarize_matrix([[1.0, 5.0], [1.0, float("nan")], [1.0, 9.0]])
    assert result["finite_fraction_by_dimension"] == [1.0, 2 / 3]
    assert result["constant_dimensions_std_le_1e-8"] == [0]


def test_action_mode_summary_preserves_typed_command_counts():
    actions = [[0.0] * 12 for _ in range(4)]
    actions[0][4], actions[0][11] = -1, -1
    actions[1][4], actions[1][11] = -1, -1
    actions[2][4], actions[2][11] = 2, 1
    actions[3][4], actions[3][11] = 2, 1
    result = summarize_action_modes(actions)
    assert result["control_mode_counts"] == {"-1": 2, "2": 2}
    assert result["gripper_close_command_counts"] == {"-1": 2, "1": 2}
