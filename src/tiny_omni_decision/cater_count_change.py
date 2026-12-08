"""Exact mask-derived CATER visible-count and count-change labels."""

from __future__ import annotations

import numpy as np

FRAME_COUNT = 33
MASK_CHANNELS = 11
MASK_HEIGHT = 64
MASK_WIDTH = 64
BACKGROUND_CHANNEL = 0
FIRST_FOREGROUND_CHANNEL = 1
LAST_FOREGROUND_CHANNEL = 10
FIRST_AUDITED_FRAME = 17
LAST_AUDITED_FRAME = 24
MASK_BYTES = FRAME_COUNT * MASK_CHANNELS * MASK_HEIGHT * MASK_WIDTH
POSITION_FLOATS = 11 * FRAME_COUNT * 3


def visible_foreground_counts(mask_bytes: bytes) -> tuple[int, ...]:
    """Count nonempty foreground instance masks in all 33 frames."""
    if len(mask_bytes) != MASK_BYTES:
        raise ValueError(f"mask byte count must be {MASK_BYTES}")
    masks = np.frombuffer(mask_bytes, dtype=np.uint8).reshape(
        FRAME_COUNT, MASK_CHANNELS, MASK_HEIGHT, MASK_WIDTH
    )
    visible = np.any(
        masks[:, FIRST_FOREGROUND_CHANNEL : LAST_FOREGROUND_CHANNEL + 1] != 0,
        axis=(-1, -2),
    )
    counts = visible.sum(axis=1)
    if np.any(counts > LAST_FOREGROUND_CHANNEL):
        raise ValueError("visible count exceeds foreground channel range")
    return tuple(int(value) for value in counts)


def visible_positions_for_frame(
    mask_bytes: bytes,
    position_values: list[float] | tuple[float, ...],
    *,
    frame: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return finite XYZ targets and visibility for foreground slots 0–9."""
    if len(mask_bytes) != MASK_BYTES:
        raise ValueError(f"mask byte count must be {MASK_BYTES}")
    if len(position_values) != POSITION_FLOATS:
        raise ValueError(f"position value count must be {POSITION_FLOATS}")
    if frame < 0 or frame >= FRAME_COUNT:
        raise ValueError("frame must be within the video")
    masks = np.frombuffer(mask_bytes, dtype=np.uint8).reshape(
        FRAME_COUNT, MASK_CHANNELS, MASK_HEIGHT, MASK_WIDTH
    )
    visible = np.any(masks[frame, 1:] != 0, axis=(-1, -2))
    positions = np.asarray(position_values, dtype=np.float64).reshape(11, FRAME_COUNT, 3)
    target_positions = positions[:10, frame].copy()
    if not np.isfinite(target_positions[visible]).all():
        raise ValueError("visible foreground object has a non-finite XYZ target")
    target_positions[~visible] = 0.0
    if not np.isfinite(target_positions).all():
        raise ValueError("sanitized target positions are non-finite")
    return target_positions.astype(np.float32), visible.astype(np.bool_)


def next_count_change_targets(
    counts: tuple[int, ...],
    *,
    first_frame: int = FIRST_AUDITED_FRAME,
    last_frame: int = LAST_AUDITED_FRAME,
) -> tuple[int, ...]:
    """Return -1/0/+1 count direction for adjacent frames in a fixed window."""
    if len(counts) != FRAME_COUNT:
        raise ValueError(f"counts must contain {FRAME_COUNT} frames")
    if first_frame < 0 or last_frame >= FRAME_COUNT or first_frame >= last_frame:
        raise ValueError("frame window must satisfy 0 <= first < last < 33")
    if any(not isinstance(value, int) or value < 0 or value > 10 for value in counts):
        raise ValueError("counts must be integer foreground counts in [0, 10]")
    return tuple(
        (counts[frame + 1] > counts[frame]) - (counts[frame + 1] < counts[frame])
        for frame in range(first_frame, last_frame)
    )


def count_change_over_horizons(
    counts: tuple[int, ...], *, origin_frame: int, horizons: tuple[int, ...]
) -> tuple[int, ...]:
    """Return count-change directions from one observed frame to future frames."""
    if len(counts) != FRAME_COUNT:
        raise ValueError(f"counts must contain {FRAME_COUNT} frames")
    if origin_frame < 0 or origin_frame >= FRAME_COUNT:
        raise ValueError("origin frame must be within the video")
    if not horizons or any(horizon < 1 for horizon in horizons):
        raise ValueError("horizons must be positive and nonempty")
    if any(origin_frame + horizon >= FRAME_COUNT for horizon in horizons):
        raise ValueError("every horizon must end within the video")
    if any(not isinstance(value, int) or value < 0 or value > 10 for value in counts):
        raise ValueError("counts must be integer foreground counts in [0, 10]")
    current = counts[origin_frame]
    return tuple(
        (counts[origin_frame + horizon] > current)
        - (counts[origin_frame + horizon] < current)
        for horizon in horizons
    )
