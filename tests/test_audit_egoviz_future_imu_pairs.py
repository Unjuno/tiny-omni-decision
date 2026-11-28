from __future__ import annotations

import numpy as np
import pytest

from scripts.audit_egoviz_future_imu_pairs import build_future_imu_pairs


def _row(sample_id: str, start: int, window: int, *, chunk: str = "clip", group: str = "g1"):
    return {
        "sample_id": sample_id,
        "split": "train",
        "group_id": group,
        "category": "walking",
        "chunk_id": chunk,
        "query_interval_ns": [start, start + 2_000_000_000],
        "candidate_window_indices": [window, window + 10, window + 11, window + 12],
        "target_option_index": 0,
    }


def test_pairs_next_nonoverlapping_train_window_and_ignores_tail() -> None:
    rows = [_row("s0", 0, 0), _row("s2", 2_000_000_000, 1), _row("s4", 4_000_000_000, 2)]
    windows = np.arange(20 * 6 * 8, dtype=np.float32).reshape(20, 6, 8)

    pairs, summary = build_future_imu_pairs(rows, windows)

    assert len(pairs) == 2
    first = next(pair for pair in pairs if pair["sample_id"] == "s0")
    assert first["future_sample_id"] == "s2"
    assert first["current_interval_ns"] == [0, 2_000_000_000]
    assert first["future_interval_ns"] == [2_000_000_000, 4_000_000_000]
    assert first["future_window_index"] == 1
    assert summary["excluded_rows"] == {"no_following_train_window": 1}
    assert summary["future_pairs"] == summary["unique_future_windows"] == 2


def test_rejects_development_rows() -> None:
    row = _row("s0", 0, 0) | {"split": "development"}

    with pytest.raises(ValueError, match="only source-train"):
        build_future_imu_pairs([row], np.zeros((20, 6, 8), dtype=np.float32))


def test_rejects_future_target_in_decision_candidates() -> None:
    rows = [_row("s0", 0, 0), _row("s2", 2_000_000_000, 1)]
    rows[0]["candidate_window_indices"][1] = 1

    with pytest.raises(ValueError, match="present among the decision candidates"):
        build_future_imu_pairs(rows, np.zeros((20, 6, 8), dtype=np.float32))


def test_rejects_nonfinite_sensor_target() -> None:
    rows = [_row("s0", 0, 0), _row("s2", 2_000_000_000, 1)]
    windows = np.zeros((20, 6, 8), dtype=np.float32)
    windows[1, 0, 0] = np.nan

    with pytest.raises(ValueError, match="future train IMU window.*must be finite"):
        build_future_imu_pairs(rows, windows)


def test_ignores_unreferenced_nonfinite_windows() -> None:
    rows = [_row("s0", 0, 0), _row("s2", 2_000_000_000, 1)]
    windows = np.zeros((20, 6, 8), dtype=np.float32)
    windows[19, 0, 0] = np.nan

    pairs, summary = build_future_imu_pairs(rows, windows)

    assert len(pairs) == 1
    assert summary["future_pairs"] == 1


def test_rejects_cross_group_future_mapping() -> None:
    rows = [
        _row("s0", 0, 0, chunk="clip-a", group="g1"),
        _row("s2", 2_000_000_000, 1, chunk="clip-a", group="g2"),
    ]

    with pytest.raises(ValueError, match="multiple session groups"):
        build_future_imu_pairs(rows, np.zeros((20, 6, 8), dtype=np.float32))
