import pytest

from scripts.pretrained_reuse.audit_robocasa_video_identity import (
    expected_video_paths,
    select_split_rows,
    summarize_video_receipts,
)
from scripts.pretrained_reuse.qc_robocasa_train_video_samples import (
    choose_one_episode_per_task,
    compare_frame_timing,
)


def _row(task: str, partition: str, episode: int, group: str, date: str = "20250819"):
    return {
        "task": task,
        "episode_index": episode,
        "group_id": group,
        "source_path": (
            f"pretrain/{partition}/{task}/{date}/lerobot/extras/"
            f"episode_{episode:06d}/ep_meta.json"
        ),
    }


def test_split_rows_keep_group_identity_and_drop_prior_rows():
    rows = [
        _row("A", "composite", 0, "train-group"),
        _row("A", "composite", 1, "validation-group"),
        _row("A", "composite", 2, "prior-group"),
    ]
    selected = select_split_rows(rows, {"train-group"}, {"validation-group"})
    assert [row["episode_index"] for row in selected["train"]] == [0]
    assert [row["episode_index"] for row in selected["validation"]] == [1]


def test_split_rows_reject_overlapping_group_splits():
    with pytest.raises(ValueError, match="group IDs overlap"):
        select_split_rows([_row("A", "composite", 0, "x")], {"x"}, {"x"})


def test_split_rows_reject_duplicate_task_episode():
    row = _row("A", "composite", 0, "train-group")
    with pytest.raises(ValueError, match="duplicate task/episode"):
        select_split_rows([row, row], {"train-group"}, set())


def test_video_paths_use_1000_episode_chunks_and_pinned_task_version():
    assert expected_video_paths(
        _row("A", "atomic", 999, "x"), ["observation.images.front"]
    ) == [
        (
            "pretrain/atomic/A/20250819/lerobot/videos/chunk-000/"
            "observation.images.front/episode_000999.mp4",
            "observation.images.front",
        )
    ]
    assert "chunk-001" in expected_video_paths(
        _row("A", "atomic", 1000, "x"), ["observation.images.front"]
    )[0][0]


def test_summary_detects_exact_cross_split_media_identity_overlap():
    receipts = [
        {
            "split": "train",
            "partition": "composite",
            "task": "A",
            "episode_index": 1,
            "feature": "observation.images.front",
            "lfs_sha256": "shared",
        },
        {
            "split": "validation",
            "partition": "composite",
            "task": "A",
            "episode_index": 2,
            "feature": "observation.images.front",
            "lfs_sha256": "shared",
        },
    ]
    summary = summarize_video_receipts(receipts)
    assert summary["cross_split_video_sha256_overlap_count"] == 1
    assert summary["cross_split_video_sha256_overlap"] == ["shared"]


def test_timing_compares_relative_stream_time_and_allows_one_frame():
    summary = compare_frame_timing(
        [10.0, 10.05, 10.10], [5.0, 5.051, 5.102], fps=20.0
    )
    assert summary["timestamp_count_match"] is True
    assert summary["within_one_frame_tolerance"] is True
    assert summary["video_sensor_start_offset_seconds"] == -5.0


def test_sample_picker_requires_train_groups_and_distinct_groups():
    rows = []
    train_groups = set()
    for index in range(40):
        task = f"Task{index:02d}"
        group = f"group-{index}"
        train_groups.add(group)
        rows.append(_row(task, "composite", index, group))
        rows.append(_row(task, "composite", index + 100, f"validation-{index}"))
    selected = choose_one_episode_per_task(rows, train_groups)
    assert len(selected) == 40
    assert {row["group_id"] for row in selected} == train_groups
