"""CATER foreground-motion Decision labels for a narrow synthetic task."""

from __future__ import annotations

from typing import Any

import numpy as np

FRAME_WINDOWS = ((0, 8), (8, 16), (16, 24), (24, 32))
VIDEO_FRAMES_PER_INPUT = 8
POSITION_SLOT_COUNT = 10
POSITION_SLOT_STRIDE = 33 * 3
MASK_SLOT_COUNT = 11
PIXELS_PER_FRAME = 64 * 64


def window_input_frame_indices(start: int, end: int) -> tuple[int, ...]:
    """Return eight deterministic frames including both ends of a 9-frame span."""
    if end - start != 8:
        raise ValueError("CATER motion windows must span eight frame transitions")
    indices = tuple(start + round(index * 8 / 7) for index in range(8))
    if len(set(indices)) != VIDEO_FRAMES_PER_INPUT or indices[-1] != end:
        raise ValueError("invalid frame selection")
    return indices


def _frame_is_visible(mask: bytes, frame: int, object_slot: int) -> bool:
    # Mask slot zero is background; object-position slot p maps to mask p+1.
    mask_slot = object_slot + 1
    start = (frame * MASK_SLOT_COUNT + mask_slot) * PIXELS_PER_FRAME
    return mask.count(0, start, start + PIXELS_PER_FRAME) != PIXELS_PER_FRAME


def build_motion_window_targets(
    mask: bytes,
    positions: list[float],
    *,
    min_displacement: float = 1e-4,
) -> list[dict[str, Any]]:
    """Label whether any visible CATER object changes 3D position per window.

    Object positions are world XYZ from the pinned CATER-with-masks records.
    A transition contributes only between consecutive sampled input frames,
    when the object mask is visible at both endpoints and both XYZ rows are
    finite. The target never consults unsampled frames. The yes/no options use
    a stable ``[no, yes]`` order.
    """
    if len(mask) != 33 * MASK_SLOT_COUNT * PIXELS_PER_FRAME:
        raise ValueError("unexpected CATER mask byte count")
    if len(positions) != 11 * POSITION_SLOT_STRIDE:
        raise ValueError("unexpected CATER object_positions float count")
    if min_displacement < 0:
        raise ValueError("min_displacement must be non-negative")
    position_array = np.asarray(positions, dtype=np.float32).reshape(11, 33, 3)
    targets = []
    for start, end in FRAME_WINDOWS:
        valid_transitions = 0
        moved_transitions = 0
        total_displacement = 0.0
        input_frame_indices = window_input_frame_indices(start, end)
        for object_slot in range(POSITION_SLOT_COUNT):
            for left_frame, right_frame in zip(
                input_frame_indices, input_frame_indices[1:], strict=False
            ):
                left = position_array[object_slot, left_frame]
                right = position_array[object_slot, right_frame]
                if not (np.isfinite(left).all() and np.isfinite(right).all()):
                    continue
                if not (
                    _frame_is_visible(mask, left_frame, object_slot)
                    and _frame_is_visible(mask, right_frame, object_slot)
                ):
                    continue
                displacement = float(np.linalg.norm(right - left))
                total_displacement += displacement
                valid_transitions += 1
                moved_transitions += int(displacement > min_displacement)
        targets.append(
            {
                "frames": [start, end],
                "input_frame_indices": list(input_frame_indices),
                "options": ["No", "Yes"],
                "target": int(moved_transitions > 0),
                "valid_object_transitions": valid_transitions,
                "moved_object_transitions": moved_transitions,
                "total_visible_world_displacement": total_displacement,
            }
        )
    return targets
