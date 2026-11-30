import numpy as np
import pytest

from scripts.pretrained_reuse.audit_robocasa_multitask_targets import summarize_dimensions
from scripts.pretrained_reuse.fit_robocasa_shared_latent_multitask import (
    _fit_normalizer,
    _normalize,
    align_future_video_rows,
)


def _record(episode, query, future, split="train", scene="scene-1"):
    return {
        "episode_index": episode,
        "query_frame_index": query,
        "future_frame_index": future,
        "history_frame_indices": [query - 60, query - 40, query - 20, query],
        "split": split,
        "scene_group": scene,
    }


def test_future_video_alignment_uses_exact_next_query_within_episode():
    rows = [_record(1, 60, 80), _record(1, 80, 100), _record(2, 60, 80)]
    ids = np.array([[1, 2, 3, 4], [2, 3, 4, 5], [6, 7, 8, 9]])
    assert align_future_video_rows(rows, ids) == {0: 1}


@pytest.mark.parametrize(
    "mutate",
    [
        lambda rows: rows[1].update(split="validation"),
        lambda rows: rows[1].update(scene_group="scene-2"),
        lambda rows: rows[1].update(history_frame_indices=[0, 20, 40, 60]),
    ],
)
def test_future_video_alignment_rejects_cross_split_scene_or_time(mutate):
    rows = [_record(1, 60, 80), _record(1, 80, 100)]
    mutate(rows)
    with pytest.raises(ValueError, match="crosses"):
        align_future_video_rows(rows, np.array([[1, 2, 3, 4], [2, 3, 4, 5]]))


def test_train_normalizer_and_dimension_audit_reject_nonfinite_values():
    values = np.array([[1.0, 3.0], [3.0, 7.0]], dtype=np.float32)
    mean, std = _fit_normalizer(values, axis=(0,))
    assert np.allclose(mean, [2.0, 5.0])
    assert np.allclose(_normalize(values, mean, std).mean(axis=0), [0.0, 0.0])
    stats = summarize_dimensions(values)
    assert stats[0]["unique_values"] == 2
    with pytest.raises(ValueError, match="finite"):
        summarize_dimensions(np.array([[np.nan]]))
