from __future__ import annotations

import math

import pytest

from tiny_omni_decision.cater_motion_task import (
    FRAME_WINDOWS,
    MASK_SLOT_COUNT,
    PIXELS_PER_FRAME,
    POSITION_SLOT_STRIDE,
    VIDEO_FRAMES_PER_INPUT,
    build_motion_window_targets,
    window_input_frame_indices,
)


def _blank_record() -> tuple[bytearray, list[float]]:
    mask = bytearray(33 * MASK_SLOT_COUNT * PIXELS_PER_FRAME)
    positions = [0.0] * (11 * POSITION_SLOT_STRIDE)
    return mask, positions


def _set_visible(mask: bytearray, frame: int, object_slot: int) -> None:
    mask_slot = object_slot + 1
    offset = (frame * MASK_SLOT_COUNT + mask_slot) * PIXELS_PER_FRAME
    mask[offset] = 255


def _set_x(positions: list[float], object_slot: int, frame: int, value: float) -> None:
    positions[(object_slot * 33 + frame) * 3] = value


def _make_object_visible(mask: bytearray, frame_indices: range) -> None:
    for frame in frame_indices:
        _set_visible(mask, frame, 0)


def test_window_inputs_are_eight_unique_frames_covering_each_window() -> None:
    assert len(FRAME_WINDOWS) == 4
    for start, end in FRAME_WINDOWS:
        indices = window_input_frame_indices(start, end)
        assert len(indices) == VIDEO_FRAMES_PER_INPUT == 8
        assert len(set(indices)) == 8
        assert indices[0] == start
        assert indices[-1] == end


def test_motion_label_uses_foreground_mask_channel_plus_one() -> None:
    mask, positions = _blank_record()
    frame_indices = window_input_frame_indices(0, 8)
    _make_object_visible(mask, range(0, 9))
    _set_x(positions, 0, frame_indices[4], 0.5)

    result = build_motion_window_targets(mask, positions)[0]

    assert result["options"] == ["No", "Yes"]
    assert result["target"] == 1
    assert result["valid_object_transitions"] == 7
    assert result["moved_object_transitions"] == 2
    assert result["input_frame_indices"] == list(frame_indices)


def test_unsampled_frame_motion_does_not_leak_into_target() -> None:
    mask, positions = _blank_record()
    _make_object_visible(mask, range(0, 9))
    _set_x(positions, 0, 4, 1.0)  # Frame 4 is intentionally not an input.

    result = build_motion_window_targets(mask, positions)[0]

    assert result["input_frame_indices"] == [0, 1, 2, 3, 5, 6, 7, 8]
    assert result["target"] == 0
    assert result["moved_object_transitions"] == 0


def test_background_channel_is_not_used_as_an_object() -> None:
    mask, positions = _blank_record()
    for frame in range(9):
        mask[(frame * MASK_SLOT_COUNT) * PIXELS_PER_FRAME] = 255
    _set_x(positions, 0, 1, 1.0)

    result = build_motion_window_targets(mask, positions)[0]

    assert result["target"] == 0
    assert result["valid_object_transitions"] == 0


def test_invisible_or_non_finite_endpoints_are_skipped() -> None:
    mask, positions = _blank_record()
    _make_object_visible(mask, [0, 1, 2, 3, 6, 7, 8])
    _set_x(positions, 0, 1, math.nan)

    result = build_motion_window_targets(mask, positions)[0]

    assert result["valid_object_transitions"] == 3


def test_bad_shapes_and_negative_threshold_fail_closed() -> None:
    mask, positions = _blank_record()
    with pytest.raises(ValueError, match="mask byte count"):
        build_motion_window_targets(mask[:-1], positions)
    with pytest.raises(ValueError, match="object_positions float count"):
        build_motion_window_targets(mask, positions[:-1])
    with pytest.raises(ValueError, match="non-negative"):
        build_motion_window_targets(mask, positions, min_displacement=-1.0)
