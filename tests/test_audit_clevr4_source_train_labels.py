from __future__ import annotations

import pytest

from scripts.pretrained_reuse.audit_clevr4_source_train_labels import audit_train_records


def _fixture():
    annotations = {
        "train-a": {
            "split": "train",
            "count": 2,
            "color": "red",
            "shape": "cube",
            "texture": "rubber",
        }
    }
    scenes = {
        "train-a": {
            "objects": [
                {"color": "red", "shape": "cube", "material": "rubber"},
                {"color": "red", "shape": "cube", "material": "rubber"},
            ]
        }
    }
    return annotations, scenes


def test_train_labels_match_exact_scene_count_and_attributes():
    annotations, scenes = _fixture()

    report = audit_train_records(annotations, scenes, ["train-a"])

    assert report["training_records"] == 1
    assert report["count_equals_scene_object_count"] is True
    assert report["attribute_labels_match_every_scene_object"] is True
    assert report["non_train_labels_scored"] is False


@pytest.mark.parametrize(
    ("field", "value"),
    [("count", 1), ("color", "blue"), ("shape", "sphere"), ("texture", "metal")],
)
def test_mismatched_target_fails_closed(field, value):
    annotations, scenes = _fixture()
    annotations["train-a"][field] = value

    with pytest.raises(ValueError):
        audit_train_records(annotations, scenes, ["train-a"])


def test_non_train_record_is_not_audited_as_training():
    annotations, scenes = _fixture()
    annotations["train-a"]["split"] = "validation"

    with pytest.raises(ValueError, match="non-train"):
        audit_train_records(annotations, scenes, ["train-a"])


def test_duplicate_training_ids_fail_closed():
    annotations, scenes = _fixture()

    with pytest.raises(ValueError, match="unique"):
        audit_train_records(annotations, scenes, ["train-a", "train-a"])
