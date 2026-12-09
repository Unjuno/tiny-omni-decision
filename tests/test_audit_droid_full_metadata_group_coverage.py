import base64
import hashlib
import io
import json

from scripts.pretrained_reuse.audit_droid_full_metadata_group_coverage import (
    _component_summary,
    _fetch_metadata,
    _ordered_payload_digest,
    build_summary,
    summarize_metadata,
)


def _record(
    *,
    object_hash: str,
    payload_hash: str,
    site_hash: str,
    robot_hash: str,
    scene_hash: str,
    task_hash: str,
):
    return {
        "object_key_sha256": object_hash,
        "metadata_payload_sha256": payload_hash,
        "identity_fields_present": {"lab": True, "uuid": True},
        "identity_fields_complete": True,
        "site_group_sha256": site_hash,
        "robot_building_group_sha256": robot_hash,
        "scene_key_sha256": scene_hash,
        "user_group_sha256": None,
        "robot_group_sha256": robot_hash,
        "task_sha256": task_hash,
        "success_true": True,
        "trajectory_length_positive": True,
        "trajectory_length": 20.0,
        "path_lab_matches_metadata": True,
    }


def test_metadata_summary_persists_only_identity_and_task_hashes():
    record = summarize_metadata(
        {
            "name": "robotics/droid_raw/1.0.1/LAB/success/metadata_example.json",
            "generation": "123",
            "size": "10",
            "md5Hash": "md5",
        },
        {
            "lab": "LAB",
            "robot_serial": "robot-secret",
            "building": "building-secret",
            "scene_id": "scene-secret",
            "user_id": "user-secret",
            "uuid": "uuid-secret",
            "current_task": "pick up the object",
            "success": True,
            "trajectory_length": 20,
        },
    )
    serialized = str(record)
    for raw_value in (
        "robot-secret",
        "building-secret",
        "scene-secret",
        "user-secret",
        "uuid-secret",
        "pick up the object",
    ):
        assert raw_value not in serialized
    assert record["path_lab_matches_metadata"]
    assert record["success_true"]
    assert record["trajectory_length_positive"]


def test_fetch_metadata_verifies_and_hashes_generation_pinned_payload(monkeypatch):
    data = json.dumps(
        {
            "lab": "LAB",
            "robot_serial": "robot-secret",
            "building": "building-secret",
            "scene_id": "scene-secret",
            "user_id": "user-secret",
            "uuid": "uuid-secret",
            "current_task": "pick up the object",
            "success": True,
            "trajectory_length": 20,
        }
    ).encode()
    item = {
        "name": "robotics/droid_raw/1.0.1/LAB/success/metadata_example.json",
        "generation": "123",
        "size": str(len(data)),
        "md5Hash": base64.b64encode(hashlib.md5(data).digest()).decode(),
    }
    monkeypatch.setattr(
        "scripts.pretrained_reuse.audit_droid_full_metadata_group_coverage.urllib.request.urlopen",
        lambda *_args, **_kwargs: io.BytesIO(data),
    )
    record, byte_count = _fetch_metadata(item)
    assert byte_count == len(data)
    assert record["metadata_payload_sha256"] == hashlib.sha256(data).hexdigest()


def test_linked_grouping_unions_shared_site_and_robot_identities():
    records = [
        _record(
            object_hash="a",
            payload_hash="1" * 64,
            site_hash="site-a",
            robot_hash="robot-a",
            scene_hash="scene-a",
            task_hash="task-a",
        ),
        _record(
            object_hash="b",
            payload_hash="2" * 64,
            site_hash="site-a",
            robot_hash="robot-b",
            scene_hash="scene-b",
            task_hash="task-b",
        ),
        _record(
            object_hash="c",
            payload_hash="3" * 64,
            site_hash="site-c",
            robot_hash="robot-c",
            scene_hash="scene-c",
            task_hash="task-c",
        ),
    ]
    summary = _component_summary(records)
    assert summary["connected_component_count"] == 2
    assert summary["component_size_max"] == 2


def test_summary_counts_unique_groups_and_task_support():
    records = [
        _record(
            object_hash="a",
            payload_hash="1" * 64,
            site_hash="site-a",
            robot_hash="robot-a",
            scene_hash="scene-a",
            task_hash="task-a",
        ),
        _record(
            object_hash="b",
            payload_hash="2" * 64,
            site_hash="site-a",
            robot_hash="robot-a",
            scene_hash="scene-a",
            task_hash="task-a",
        ),
    ]
    summary = build_summary(records)
    assert summary["records"]["records"] == 2
    assert summary["source_group_dimensions"]["scene_key_sha256"]["unique_groups"] == 1
    assert summary["exact_normalized_task_support"]["unique_task_hashes"] == 1
    assert summary["conservative_linked_grouping"]["connected_component_count"] == 1


def test_payload_digest_is_independent_of_network_completion_order():
    records = [
        {"object_key_sha256": "b", "metadata_payload_sha256": "2" * 64},
        {"object_key_sha256": "a", "metadata_payload_sha256": "1" * 64},
    ]
    assert _ordered_payload_digest(records) == _ordered_payload_digest(list(reversed(records)))
