import io
import json
import zipfile

import pytest

from scripts.audit_hoi_all_instance_annotations import parse_instances_zip


def make_zip(payload):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr("instance_annotations_3d/instances.json", json.dumps(payload))
        archive.writestr("instance_annotations_3d/points/001.ply", b"point cloud payload")
    return stream.getvalue()


def test_reads_only_instance_metadata_and_counts_multiple_classes():
    payload = {
        "rec_loc": "env_1",
        "setup": "001",
        "num_instances": 2,
        "items": [
            {"index": 1, "class": "prismatic", "num_points_3d": 100},
            {"index": 2, "class": "revolute", "num_points_3d": 200},
        ],
    }
    result = parse_instances_zip(make_zip(payload))
    assert result["class_counts"] == {"prismatic": 1, "revolute": 1}
    assert result["contains_axis_named_field"] is False
    assert result["ply_payload_opened"] is False


def test_rejects_count_mismatch():
    payload = {"num_instances": 2, "items": [{"class": "prismatic"}]}
    with pytest.raises(ValueError, match="invalid instance count"):
        parse_instances_zip(make_zip(payload))


def test_rejects_missing_or_duplicate_instances_json():
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr("a/instance_annotations_3d/instances.json", "{}")
        archive.writestr("b/instance_annotations_3d/instances.json", "{}")
    with pytest.raises(ValueError, match="found 2"):
        parse_instances_zip(stream.getvalue())
