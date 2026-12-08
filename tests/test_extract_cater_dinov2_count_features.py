from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from scripts.pretrained_reuse.extract_cater_dinov2_count_features import (  # noqa: E402
    INPUT_FRAME_INDICES,
    _save_split,
    _split_for_video,
    _target_count,
)


def test_split_is_deterministic_and_forces_label_exposed_shards_to_train() -> None:
    video_hash = "a" * 64

    assert _split_for_video(video_hash, 0, 17) == "train"
    assert _split_for_video(video_hash, 50, 17) == "train"
    assert _split_for_video(video_hash, 99, 17) == "train"
    assert _split_for_video(video_hash, 7, 17) == _split_for_video(video_hash, 7, 17)
    assert _split_for_video(video_hash, 7, 17) in {"train", "validation"}


def test_frame24_count_excludes_background_and_counts_visible_foreground_masks() -> None:
    masks = bytearray(33 * 11 * 64 * 64)
    frame_offset = 24 * 11 * 64 * 64
    masks[frame_offset] = 255  # Background must not count.
    masks[frame_offset + 1 * 64 * 64] = 255
    masks[frame_offset + 4 * 64 * 64] = 255
    masks[frame_offset + 9 * 64 * 64] = 255

    assert _target_count(bytes(masks)) == 3


def test_saved_feature_split_is_typed_and_keeps_id_order(tmp_path) -> None:
    feature = np.arange(len(INPUT_FRAME_INDICES) * 384, dtype=np.float32).reshape(
        1, len(INPUT_FRAME_INDICES), 384
    )
    result = _save_split(tmp_path, "train", [feature], [6], ["b" * 64])

    saved_features = np.load(tmp_path / "train-features.npy", allow_pickle=False)
    saved_labels = np.load(tmp_path / "train-labels.npy", allow_pickle=False)
    saved_ids = (tmp_path / "train-video-ids.txt").read_text(encoding="ascii").splitlines()
    assert result["feature_shape"] == [1, 8, 384]
    assert saved_features.dtype == np.float16
    assert saved_labels.tolist() == [6]
    assert saved_ids == ["b" * 64]


def test_empty_validation_split_has_valid_feature_shape(tmp_path) -> None:
    result = _save_split(tmp_path, "validation", [], [], [])

    saved_features = np.load(tmp_path / "validation-features.npy", allow_pickle=False)
    saved_labels = np.load(tmp_path / "validation-labels.npy", allow_pickle=False)
    assert result["examples"] == 0
    assert saved_features.shape == (0, 8, 384)
    assert saved_labels.size == 0
