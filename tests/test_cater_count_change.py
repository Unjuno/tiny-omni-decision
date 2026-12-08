from __future__ import annotations

import pytest

from tiny_omni_decision.cater_count_change import (
    FIRST_AUDITED_FRAME,
    LAST_AUDITED_FRAME,
    MASK_BYTES,
    MASK_CHANNELS,
    MASK_HEIGHT,
    MASK_WIDTH,
    count_change_over_horizons,
    next_count_change_targets,
    visible_foreground_counts,
    visible_positions_for_frame,
)


def _set_pixel(mask: bytearray, frame: int, channel: int, value: int = 1) -> None:
    offset = ((frame * MASK_CHANNELS + channel) * MASK_HEIGHT * MASK_WIDTH)
    mask[offset] = value


def test_visible_counts_ignore_background_and_count_antialiased_foreground() -> None:
    mask = bytearray(MASK_BYTES)
    _set_pixel(mask, 17, 0, 255)
    _set_pixel(mask, 17, 1, 1)
    _set_pixel(mask, 17, 2, 128)
    _set_pixel(mask, 18, 10, 255)

    counts = visible_foreground_counts(bytes(mask))

    assert counts[17] == 2
    assert counts[18] == 1
    assert len(counts) == 33
    assert counts[16] == 0


def test_next_count_change_targets_use_fixed_adjacent_frames() -> None:
    counts = [5] * 33
    counts[FIRST_AUDITED_FRAME + 1] = 6
    counts[FIRST_AUDITED_FRAME + 2] = 6
    counts[FIRST_AUDITED_FRAME + 3] = 4

    targets = next_count_change_targets(tuple(counts))

    assert targets == (1, 0, -1, 1, 0, 0, 0)
    assert len(targets) == LAST_AUDITED_FRAME - FIRST_AUDITED_FRAME


def test_fixed_origin_horizon_targets_share_the_observed_count() -> None:
    counts = [5] * 33
    counts[18] = 6
    counts[19] = 4
    counts[21] = 7

    targets = count_change_over_horizons(
        tuple(counts), origin_frame=17, horizons=(1, 2, 4, 7)
    )

    assert targets == (1, -1, 1, 0)


def test_count_change_target_rejects_invalid_counts_and_windows() -> None:
    with pytest.raises(ValueError, match="counts must contain"):
        next_count_change_targets((1, 2))
    with pytest.raises(ValueError, match=r"in \[0, 10\]"):
        next_count_change_targets(tuple([0] * 32 + [11]))
    with pytest.raises(ValueError, match="frame window"):
        next_count_change_targets(tuple([0] * 33), first_frame=8, last_frame=8)
    with pytest.raises(ValueError, match="end within the video"):
        count_change_over_horizons(tuple([0] * 33), origin_frame=30, horizons=(4,))


def test_visible_count_rejects_wrong_mask_size() -> None:
    with pytest.raises(ValueError, match="mask byte count"):
        visible_foreground_counts(b"short")


def test_visible_positions_apply_foreground_channel_to_position_row_offset() -> None:
    mask = bytearray(MASK_BYTES)
    positions = [float(index) for index in range(11 * 33 * 3)]
    _set_pixel(mask, 24, 1)
    _set_pixel(mask, 24, 10)

    target, visible = visible_positions_for_frame(mask, positions, frame=24)

    assert visible.tolist() == [True, False, False, False, False, False, False, False, False, True]
    assert target[0].tolist() == positions[(0 * 33 + 24) * 3 : (0 * 33 + 24) * 3 + 3]
    assert target[9].tolist() == positions[(9 * 33 + 24) * 3 : (9 * 33 + 24) * 3 + 3]
    assert target[1:9].tolist() == [[0.0, 0.0, 0.0]] * 8


def test_visible_positions_reject_nonfinite_visible_xyz_but_ignore_invisible() -> None:
    mask = bytearray(MASK_BYTES)
    positions = [0.0] * (11 * 33 * 3)
    positions[(1 * 33 + 24) * 3] = float("nan")
    visible_positions_for_frame(mask, positions, frame=24)

    _set_pixel(mask, 24, 2)
    with pytest.raises(ValueError, match="visible foreground object"):
        visible_positions_for_frame(mask, positions, frame=24)
