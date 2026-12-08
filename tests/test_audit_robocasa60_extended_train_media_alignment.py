import pytest

from scripts.pretrained_reuse.audit_robocasa60_extended_train_media_alignment import (
    select_one_train_episode_per_task,
)


def test_one_train_episode_per_task_is_stable_and_covers_all_twenty_tasks():
    rows = [
        {
            "partition": "composite",
            "task": f"Task{task:02d}",
            "episode_index": episode,
            "source_path": (
                f"pretrain/composite/Task{task:02d}/v1/lerobot/extras/"
                f"episode_{episode:06d}/ep_meta.json"
            ),
            "group_id": f"group-{task}-{episode}",
        }
        for task in range(20)
        for episode in (3, 8, 13)
    ]

    first = select_one_train_episode_per_task(rows)
    second = select_one_train_episode_per_task(list(reversed(rows)))

    assert first == second
    assert len(first) == 20
    assert len({row["task"] for row in first}) == 20


def test_one_train_episode_per_task_fails_closed_on_incomplete_cohort():
    rows = [
        {
            "partition": "atomic",
            "task": "OnlyTask",
            "episode_index": 1,
            "source_path": "pretrain/atomic/OnlyTask/v1/lerobot/extras/episode_000001/ep_meta.json",
            "group_id": "group-a",
        }
    ]

    with pytest.raises(ValueError, match="exactly 20"):
        select_one_train_episode_per_task(rows)
