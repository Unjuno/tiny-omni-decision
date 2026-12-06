from __future__ import annotations

import json

import pytest

from scripts.audit_hoi_confirmed_interactions import (
    parse_indices,
    summarize_records,
    summarize_scene_joint_metadata,
)


def payload(*, label: str, index: int = 1) -> bytes:
    return json.dumps(
        {
            "window_0": {
                "start_ns": 100,
                "end_ns": 200,
                "duration_s": 1e-7,
                "single_word_description": label,
                "index": index,
            }
        }
    ).encode()


def test_parse_confirmed_annotation_index_ranges_and_lists() -> None:
    assert parse_indices("interaction_splitting_info_1-3_confirmed.json") == {1, 2, 3}
    assert parse_indices("interaction_splitting_info_1-3_confirmed-1.json") == {1, 2, 3}
    assert parse_indices("interaction_splitting_info_1-3-5_confirmed.json") == {1, 3, 5}


def test_summary_deduplicates_repeated_views_and_reports_mode_intersection() -> None:
    records = [
        {
            "directory": "kitchen_7/gripper",
            "filename": "interaction_splitting_info_1-2_confirmed.json",
            "payload": payload(label="open"),
        },
        {
            "directory": "kitchen_7/hand",
            "filename": "interaction_splitting_info_1-2_confirmed.json",
            "payload": payload(label="close"),
        },
        {
            "directory": "kitchen_7/umi",
            "filename": "interaction_splitting_info_1-2_confirmed.json",
            "payload": payload(label="open"),
        },
    ]

    result = summarize_records(records)

    assert result["unique_scene_index_candidate_groups"] == 1
    assert result["label_window_counts"] == {"close": 1, "open": 2}
    assert result["by_manipulation_mode"]["gripper"]["candidate_scene_index_groups"] == 1
    assert result["pairwise_mode_group_intersections"]["gripper&hand"] == 1
    assert result["pairwise_mode_group_intersections"]["gripper&umi"] == 1


def test_summary_rejects_duplicate_annotation_paths() -> None:
    record = {
        "directory": "kitchen_7/gripper",
        "filename": "interaction_splitting_info_1-2_confirmed.json",
        "payload": payload(label="open"),
    }
    with pytest.raises(ValueError, match="duplicate confirmed annotation path"):
        summarize_records([record, record])


def test_summary_deduplicates_exact_publisher_copy_but_keeps_its_hash() -> None:
    first = {
        "directory": "kitchen_7/gripper",
        "filename": "interaction_splitting_info_1-2_confirmed.json",
        "payload": payload(label="open"),
    }
    copy = {
        **first,
        "filename": "interaction_splitting_info_1-2_confirmed-1.json",
    }

    result = summarize_records([first, copy])

    assert result["confirmed_annotation_files"] == 2
    assert result["unique_logical_annotation_sets"] == 1
    assert len(result["exact_duplicate_annotation_copies"]) == 1
    assert result["label_window_counts"] == {"open": 1}


def test_summary_rejects_conflicting_publisher_annotation_copies() -> None:
    first = {
        "directory": "kitchen_7/gripper",
        "filename": "interaction_splitting_info_1-2_confirmed.json",
        "payload": payload(label="open"),
    }
    conflict = {
        **first,
        "filename": "interaction_splitting_info_1-2_confirmed-1.json",
        "payload": payload(label="close"),
    }

    with pytest.raises(ValueError, match="conflicting confirmed annotation copies"):
        summarize_records([first, conflict])


def test_summary_rejects_window_index_outside_filename_range() -> None:
    record = {
        "directory": "kitchen_7/gripper",
        "filename": "interaction_splitting_info_1-2_confirmed.json",
        "payload": payload(label="open", index=3),
    }
    with pytest.raises(ValueError, match="outside filename range"):
        summarize_records([record])


def test_summary_keeps_labeled_windows_with_missing_group_identity_visible() -> None:
    missing_index = json.dumps(
        {
            "window_0": {
                "start_ns": 100,
                "end_ns": 200,
                "duration_s": 1e-7,
                "single_word_description": "open",
                "index": None,
            }
        }
    ).encode()
    record = {
        "directory": "kitchen_7/gripper",
        "filename": "interaction_splitting_info_1-2_confirmed.json",
        "payload": missing_index,
    }

    result = summarize_records([record])

    assert result["label_window_counts"] == {"open": 1}
    assert result["label_windows_without_group_identity"] == 1
    assert result["unique_scene_index_candidate_groups"] == 0


def test_summary_separates_invalid_duration_from_valid_timestamp_interval() -> None:
    zero_duration = json.dumps(
        {
            "window_0": {
                "start_ns": 100,
                "end_ns": 200,
                "duration_s": 0,
                "single_word_description": "open",
                "index": 1,
            }
        }
    ).encode()
    record = {
        "directory": "kitchen_7/gripper",
        "filename": "interaction_splitting_info_1-2_confirmed.json",
        "payload": zero_duration,
    }

    result = summarize_records([record])

    assert result["invalid_timestamp_intervals"] == []
    assert len(result["nonpositive_duration_windows"]) == 1
    assert result["duration_mismatch_windows"] == []


def test_scene_joint_metadata_joins_group_keys_and_reports_missing_targets() -> None:
    scene_records = [
        {
            "scene": "kitchen_7",
            "filename": "kitchen_7.json",
            "payload": json.dumps(
                {
                    "1": {"type": "revolute", "position": [0, 0, 0], "axis": [0, 0, 1]},
                    "2": {"type": "prismatic", "position": [0, 0, 0], "axis": [1, 0, 0]},
                }
            ).encode(),
        }
    ]

    result = summarize_scene_joint_metadata(
        scene_records, ["kitchen_7/1", "kitchen_7/2", "kitchen_7/3"]
    )

    assert result["all_scene_joint_type_counts"] == {"prismatic": 1, "revolute": 1}
    assert result["confirmed_candidate_group_joint_type_counts"] == {
        "prismatic": 1,
        "revolute": 1,
    }
    assert result["confirmed_candidate_groups_without_joint_metadata"] == ["kitchen_7/3"]
