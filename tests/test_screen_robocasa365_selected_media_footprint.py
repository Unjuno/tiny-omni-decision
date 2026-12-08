from __future__ import annotations

import pytest

from scripts.pretrained_reuse.screen_robocasa365_selected_media_footprint import (
    summarize_selected_file_sizes,
)


def _file(path: str, size: int) -> dict[str, object]:
    return {"type": "file", "path": path, "size": size}


def test_counts_only_selected_episodes_and_path_a_camera() -> None:
    root = "pretrain/composite/TaskA/20250730/lerobot"
    items = [
        _file(f"{root}/data/chunk-000/episode_0.parquet", 100),
        _file(
            f"{root}/videos/chunk-000/observation.images.robot0_agentview_left/episode_0.mp4",
            1000,
        ),
        _file(f"{root}/data/chunk-000/episode_1.parquet", 200),
        _file(
            f"{root}/videos/chunk-000/observation.images.robot0_agentview_left/episode_1.mp4",
            2000,
        ),
        _file(f"{root}/data/chunk-000/episode_2.parquet", 300),
        _file(
            f"{root}/videos/chunk-000/observation.images.robot0_agentview_right/episode_0.mp4",
            9999,
        ),
    ]

    result = summarize_selected_file_sizes(
        items=items,
        episode_groups={0: "train-group", 1: "validation-group", 2: "excluded"},
        train_groups={"train-group", "absent-from-this-task"},
        validation_groups={"validation-group"},
    )

    assert result["selected_episode_counts"] == {
        "train": 1,
        "validation": 1,
        "excluded_prior_or_reserved": 1,
    }
    assert result["bytes"]["parquet"] == {"train": 100, "validation": 200, "combined": 300}
    assert result["bytes"]["video"] == {"train": 1000, "validation": 2000, "combined": 3000}
    assert result["bytes"]["combined"] == {
        "train": 1100,
        "validation": 2200,
        "combined": 3300,
    }


def test_rejects_split_group_overlap() -> None:
    with pytest.raises(ValueError, match="overlap"):
        summarize_selected_file_sizes(
            items=[],
            episode_groups={0: "shared"},
            train_groups={"shared"},
            validation_groups={"shared"},
        )


def test_rejects_missing_selected_media() -> None:
    with pytest.raises(ValueError, match="missing parquet"):
        summarize_selected_file_sizes(
            items=[],
            episode_groups={0: "train"},
            train_groups={"train"},
            validation_groups=set(),
        )


def test_rejects_unmapped_episode_asset() -> None:
    with pytest.raises(ValueError, match="without identity metadata"):
        summarize_selected_file_sizes(
            items=[_file("pretrain/x/y/z/data/chunk-000/episode_7.parquet", 1)],
            episode_groups={0: "train"},
            train_groups={"train"},
            validation_groups=set(),
        )
