from __future__ import annotations

import pytest

from scripts.pretrained_reuse.audit_adl_audio_vibration_source import (
    summarize_device_metadata,
)


def _devices() -> list[dict[str, list[float | int]]]:
    base = {"timestamp": [1.0, 2.0], "trial": [10, 11], "participant": [2, 4]}
    devices = []
    for offset in (0.0, 0.02, -0.01, 0.03, -0.02):
        devices.append(
            {
                "timestamp": [value + offset for value in base["timestamp"]],
                "trial": list(base["trial"]),
                "participant": list(base["participant"]),
            }
        )
    return devices


def test_summarizes_group_ids_and_small_cross_device_clock_offsets() -> None:
    summary = summarize_device_metadata(_devices())

    assert summary["rows_per_device"] == [2, 2, 2, 2, 2]
    assert summary["unique_trials"] == 2
    assert summary["participant_counts"] == {"2": 1, "4": 1}
    assert summary["participant_trial_groups"] == 2
    assert summary["timestamp_offset_seconds"]["max_abs"] == pytest.approx(0.03)


def test_rejects_trial_order_mismatch_across_devices() -> None:
    devices = _devices()
    devices[3]["trial"] = [11, 10]

    with pytest.raises(ValueError, match="trial order differs"):
        summarize_device_metadata(devices)


def test_rejects_duplicate_participant_trial_group() -> None:
    devices = _devices()
    for device in devices:
        device["participant"] = [2, 2]
        device["trial"] = [10, 10]

    with pytest.raises(ValueError, match="repeats a participant/trial pair"):
        summarize_device_metadata(devices)


def test_rejects_non_finite_timestamp() -> None:
    devices = _devices()
    devices[0]["timestamp"][1] = float("nan")

    with pytest.raises(ValueError, match="non-finite timestamps"):
        summarize_device_metadata(devices)
