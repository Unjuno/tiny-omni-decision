from __future__ import annotations

import pytest

from scripts.extract_robocasa_frozen_videoprism_features import (
    DATA_ARCHIVE_SHA256,
    _episode_assignments,
    _ordered_examples,
    _read_manifest,
    history_frame_indices,
)


def test_history_windows_are_causal_and_have_fixed_frame_count() -> None:
    assert history_frame_indices(0) == (0, 0, 0, 0, 0, 0, 0, 0)
    assert history_frame_indices(20) == (0, 3, 6, 9, 11, 14, 17, 20)
    assert history_frame_indices(40) == (20, 23, 26, 29, 31, 34, 37, 40)
    for query in range(0, 500, 7):
        indices = history_frame_indices(query)
        assert len(indices) == 8
        assert min(indices) >= 0
        assert max(indices) <= query


def test_history_window_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="nonnegative"):
        history_frame_indices(-1)
    with pytest.raises(ValueError, match="positive"):
        history_frame_indices(1, num_frames=0)


def test_manifest_rejects_cross_split_group_overlap() -> None:
    manifest = {
        "source_archive_sha256": DATA_ARCHIVE_SHA256,
        "train": {"group_episode_targets": {"1:2": []}},
        "validation": {"group_episode_targets": {"1:2": []}},
    }
    with pytest.raises(ValueError, match="group overlaps"):
        _read_manifest_from_object(manifest)


def _read_manifest_from_object(manifest: dict[str, object]) -> None:
    import json
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "manifest.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        _read_manifest(path)


def test_episode_assignments_reject_episode_identity_overlap() -> None:
    manifest = {
        "train": {"group_episode_targets": {"1:2": [{"episode_index": 4}]}},
        "validation": {"group_episode_targets": {"2:3": [{"episode_index": 4}]}},
    }
    with pytest.raises(ValueError, match="episode identity overlaps"):
        _episode_assignments(manifest)


def test_example_ids_preserve_sorted_group_episode_and_causal_indices() -> None:
    episodes = {
        2: {"length": 61, "tasks": [9]},
        1: {"length": 41, "tasks": [8]},
    }
    rows = _ordered_examples(episodes, {"1": "b", "2": "a"}, "train")
    assert [row["id"] for row in rows] == [
        "steam_microwave/episode_2/frame_0",
        "steam_microwave/episode_2/frame_20",
        "steam_microwave/episode_2/frame_40",
        "steam_microwave/episode_1/frame_0",
        "steam_microwave/episode_1/frame_20",
    ]
    assert all(max(row["history_frames"]) <= row["query_frame"] for row in rows)
    assert all(row["future_frame"] == row["query_frame"] + 20 for row in rows)
