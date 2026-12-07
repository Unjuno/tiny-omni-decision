"""Tests for the metadata-only BigEarthNet parent-scene split audit."""

from __future__ import annotations

import pytest

from scripts.pretrained_reuse.audit_bigearthnet_v2_parent_scene_splits import (
    _parent_scene,
    audit_rows,
)


def test_parent_scene_removes_only_final_patch_grid_coordinates() -> None:
    patch = "S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP_26_57"

    assert _parent_scene(patch) == "S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP"


def test_reports_scene_overlap_even_when_patch_ids_are_distinct() -> None:
    rows = [
        {"patch_id": "S2A_scene_T33UUP_1_2", "split": "train"},
        {"patch_id": "S2A_scene_T33UUP_1_3", "split": "validation"},
        {"patch_id": "S2A_other_T33VUP_1_2", "split": "test"},
    ]

    result = audit_rows(rows)

    assert result["rows_by_split"] == {"train": 1, "validation": 1, "test": 1}
    assert result["unique_parent_s2_scenes_by_split"] == {
        "train": 1,
        "validation": 1,
        "test": 1,
    }
    assert result["parent_s2_scene_overlap_by_split_pair"] == {
        "train__validation": 1,
        "train__test": 0,
        "validation__test": 0,
    }
    assert result["validation_scenes_all_overlap_train"] is True
    assert result["test_scenes_all_overlap_train"] is False


def test_rejects_same_patch_id_assigned_to_multiple_splits() -> None:
    rows = [
        {"patch_id": "S2A_scene_T33UUP_1_2", "split": "train"},
        {"patch_id": "S2A_scene_T33UUP_1_2", "split": "test"},
    ]

    with pytest.raises(ValueError, match="multiple splits"):
        audit_rows(rows)


@pytest.mark.parametrize(
    "patch_id",
    ["not-a-patch", "S1B_scene_2_3", "S2B_scene_x_3"],
)
def test_rejects_malformed_or_non_s2_patch_ids(patch_id: str) -> None:
    with pytest.raises(ValueError, match="patch ID"):
        _parent_scene(patch_id)
