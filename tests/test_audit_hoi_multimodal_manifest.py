import json

import pytest

from scripts.audit_hoi_multimodal_manifest import audit_manifest_bytes


def _entry(path: str, size: int) -> dict[str, object]:
    return {"id": size, "path": path, "size": size}


def test_pairs_streams_by_recording_group_not_location_only() -> None:
    payload = json.dumps(
        [
            _entry(
                "room_a/gripper/aria_gripper/room_a_1-2_gripper_vrs/camera_rgb-1.zip",
                100,
            ),
            _entry(
                "room_a/gripper/gripper/room_a_1-2_gripper_bag/force_torque.zip",
                5,
            ),
            _entry(
                "room_a/gripper/gripper/room_a_1-2_gripper_bag/digit.zip",
                6,
            ),
            _entry(
                "room_a/gripper/aria_gripper/room_a_3-4_gripper_vrs/camera_rgb.zip",
                200,
            ),
            _entry(
                "room_a/gripper/gripper/room_a_5-6_gripper_bag/force_torque.zip",
                7,
            ),
            _entry(
                "room_a/gripper/gripper/room_a_5-6_gripper_bag/digit.zip",
                8,
            ),
        ]
    ).encode()

    result = audit_manifest_bytes(payload)

    assert result["entry_count"] == 6
    assert result["indexed_location_count"] == 1
    assert result["aligned_video_force_tactile_group_count"] == 1
    assert result["aligned_video_force_tactile_total_bytes"] == 111
    assert result["smallest_aligned_group"]["recording_group"] == (
        "room_a_1-2_gripper"
    )


def test_requires_video_force_and_tactile_streams() -> None:
    payload = json.dumps(
        [
            _entry(
                "room_a/gripper/aria_gripper/room_a_1_gripper_vrs/camera_rgb.zip",
                100,
            ),
            _entry(
                "room_a/gripper/gripper/room_a_1_gripper_bag/force_torque.zip",
                5,
            ),
        ]
    ).encode()

    result = audit_manifest_bytes(payload)

    assert result["aligned_video_force_tactile_group_count"] == 0
    assert result["aligned_video_force_tactile_total_bytes"] == 0


@pytest.mark.parametrize("payload", [b"not-json", b"{}", b"[null]"])
def test_rejects_malformed_manifest(payload: bytes) -> None:
    with pytest.raises(ValueError):
        audit_manifest_bytes(payload)
