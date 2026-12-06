import io
import json
import zipfile

import pytest

from scripts.audit_hoi_instance_annotation_zip import summarize_archive


def archive_with_instances(items, count=None):
    payload = {
        "rec_loc": "fixture",
        "setup": "001",
        "num_instances": len(items) if count is None else count,
        "items": items,
    }
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr("instance_annotations_3d/instances.json", json.dumps(payload))
    return stream.getvalue()


def test_summarizes_static_instance_schema_without_axis_claim():
    result = summarize_archive(archive_with_instances([
        {"index": 1, "class": "prismatic", "num_points_3d": 12, "handle_support_points": 3}
    ]))
    assert result["class_counts"] == {"prismatic": 1}
    assert result["has_numeric_axis_ground_truth"] is False
    assert result["fields_with_axis_or_motion_terms"] == []


def test_rejects_instance_count_mismatch():
    with pytest.raises(ValueError, match="invalid item/count"):
        summarize_archive(archive_with_instances([{"class": "prismatic"}], count=2))


def test_rejects_missing_or_ambiguous_instance_json():
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr("a/instances.json", "{}")
        archive.writestr("b/instances.json", "{}")
    with pytest.raises(ValueError, match="exactly one instances.json"):
        summarize_archive(stream.getvalue())
