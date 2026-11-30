import numpy as np
import pytest

from scripts.pretrained_reuse.fit_robocasa_multitask import (
    _per_task_future_video_mse,
    align_future_video_targets,
)


def _record(task, query, future, *, split="train", scene="scene-1"):
    return {
        "task": task,
        "episode_index": 7,
        "query_frame_index": query,
        "future_frame_index": future,
        "history_frame_indices": [query - 60, query - 40, query - 20, query],
        "split": split,
        "scene_group": scene,
    }


def test_future_video_alignment_is_task_episode_scene_and_split_local():
    rows = [
        _record("task-a", 60, 80),
        _record("task-a", 80, 100),
        _record("task-b", 60, 80, scene="scene-b"),
        _record("task-b", 80, 100, scene="scene-b"),
    ]
    feature_ids = np.arange(16, dtype=np.int64).reshape(4, 4)
    features = np.repeat(np.arange(16, dtype=np.float32)[:, None], 768, axis=1)

    targets, valid = align_future_video_targets(rows, feature_ids, features)

    assert valid.tolist() == [True, False, True, False]
    assert np.all(targets[0] == 7.0)
    assert np.all(targets[2] == 15.0)


@pytest.mark.parametrize(
    "changed_row",
    [
        {"split": "validation"},
        {"scene_group": "different-scene"},
    ],
)
def test_future_video_alignment_rejects_cross_split_or_scene_targets(changed_row):
    rows = [_record("task-a", 60, 80), _record("task-a", 80, 100)]
    rows[1].update(changed_row)
    with pytest.raises(ValueError, match="crosses"):
        align_future_video_targets(
            rows,
            np.arange(8, dtype=np.int64).reshape(2, 4),
            np.ones((8, 768), dtype=np.float32),
        )


def test_future_video_alignment_rejects_duplicate_identity_and_invalid_indices():
    rows = [_record("task-a", 60, 80), _record("task-a", 60, 100)]
    with pytest.raises(ValueError, match="duplicate"):
        align_future_video_targets(
            rows,
            np.arange(8, dtype=np.int64).reshape(2, 4),
            np.ones((8, 768), dtype=np.float32),
        )

    rows = [_record("task-a", 60, 80)]
    with pytest.raises(ValueError, match="outside"):
        align_future_video_targets(
            rows,
            np.full((1, 4), 8, dtype=np.int64),
            np.ones((8, 768), dtype=np.float32),
        )


def test_future_video_error_metrics_are_grouped_by_the_requested_task():
    errors = np.asarray([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]], dtype=np.float64)
    result = _per_task_future_video_mse(errors, np.asarray([True, True, False]), ["a", "b", "a"])

    assert result == {"a": {"count": 1, "mse": 0.5}, "b": {"count": 1, "mse": 2.0}}
