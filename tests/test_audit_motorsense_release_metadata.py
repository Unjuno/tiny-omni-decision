import pytest

from scripts.pretrained_reuse.audit_motorsense_release_metadata import (
    parse_next_link,
    summarize_inventory,
)


def test_parse_next_link_returns_cursor_url_only():
    assert parse_next_link('<https://example.test/tree?cursor=abc>; rel="next"') == (
        "https://example.test/tree?cursor=abc"
    )
    assert parse_next_link('<https://example.test/tree>; rel="prev"') is None
    assert parse_next_link(None) is None


def test_inventory_aggregates_recording_groups_without_exposing_paths():
    result = summarize_inventory(
        [
            {"type": "directory", "path": "recordings"},
            {"type": "file", "path": "recordings/R1/frames.tar", "size": 100},
            {"type": "file", "path": "recordings/R1/left.csv", "size": 10},
            {"type": "file", "path": "annotations/actions.csv", "size": 20},
            {"type": "file", "path": "checkpoints/model.safetensors", "size": 30},
            {"type": "file", "path": "metadata/recordings.csv", "size": 4},
        ]
    )
    assert result == {
        "tree_entries": 6,
        "files": 5,
        "total_bytes": 164,
        "recording_directories": 1,
        "recording_frame_archives": 1,
        "recording_files": 2,
        "annotation_bytes": 20,
        "checkpoint_bytes": 30,
        "metadata_bytes": 4,
        "explicit_license_document_count": 0,
    }
    assert "R1" not in str(result)


def test_inventory_rejects_duplicate_paths_and_bad_sizes():
    duplicate = [
        {"type": "file", "path": "recordings/R1/frames.tar", "size": 1},
        {"type": "file", "path": "recordings/R1/frames.tar", "size": 1},
    ]
    with pytest.raises(ValueError, match="unique"):
        summarize_inventory(duplicate)
    with pytest.raises(ValueError, match="non-negative"):
        summarize_inventory([{"type": "file", "path": "x", "size": -1}])
