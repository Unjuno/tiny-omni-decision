import pytest

from scripts.pretrained_reuse.audit_robocasa_multitask_train_action_support import (
    parquet_source_path,
    select_frozen_train_rows,
)


def _row(task: str, partition: str, episode: int, group: str):
    return {
        "task": task,
        "episode_index": episode,
        "group_id": group,
        "source_path": (
            f"pretrain/{partition}/{task}/20250819/lerobot/extras/"
            f"episode_{episode:06d}/ep_meta.json"
        ),
    }


def test_frozen_train_selector_omits_validation_and_prior_rows():
    rows = [
        _row("A", "composite", 0, "1:1"),
        _row("B", "atomic", 1, "2:2"),
        _row("C", "composite", 2, "3:3"),
    ]
    selected = select_frozen_train_rows(
        rows,
        {"1:1"},
        {"2:2"},
        expected_candidate_groups=3,
        expected_fresh_groups=2,
    )
    assert [(row["task"], row["episode_index"]) for row in selected] == [("A", 0)]


def test_frozen_train_selector_rejects_duplicate_task_episode():
    rows = [_row("A", "composite", 0, "1:1"), _row("A", "composite", 0, "1:1")]
    with pytest.raises(ValueError, match="duplicate task/episode"):
        select_frozen_train_rows(
            rows,
            {"1:1"},
            set(),
            expected_candidate_groups=1,
            expected_fresh_groups=1,
        )


def test_frozen_train_selector_fails_closed_on_non_pretrain_path():
    row = _row("A", "composite", 0, "1:1")
    row["source_path"] = "target/composite/A/ep_meta.json"
    with pytest.raises(ValueError, match="only frozen PRETRAIN"):
        select_frozen_train_rows(
            [row],
            {"1:1"},
            set(),
            expected_candidate_groups=1,
            expected_fresh_groups=1,
        )


def test_parquet_path_uses_pinned_1000_episode_chunking_and_pretrain_root():
    assert parquet_source_path(_row("A", "atomic", 123, "1:1")) == (
        "pretrain/atomic/A/20250819/lerobot/data/chunk-000/episode_000123.parquet"
    )
    assert parquet_source_path(_row("A", "atomic", 999, "1:1")).endswith(
        "/chunk-000/episode_000999.parquet"
    )
    assert parquet_source_path(_row("A", "atomic", 1000, "1:1")).endswith(
        "/chunk-001/episode_001000.parquet"
    )
