from __future__ import annotations

from pathlib import Path

import pytest

from scripts.pretrained_reuse.audit_wake_egocentric_source import (
    _array_count,
    _media_overlap,
    read_checksums,
)


def test_checksum_reader_normalizes_paths_and_rejects_duplicates(tmp_path: Path) -> None:
    digest = "a" * 64
    path = tmp_path / "SHA256SUMS"
    path.write_text(f"{digest}  videos\\clip.mp4\n", encoding="utf-8")
    assert read_checksums(path) == {"videos/clip.mp4": digest}

    path.write_text(f"{digest}  videos/clip.mp4\n{digest}  videos/clip.mp4\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        read_checksums(path)


def test_array_count_handles_parquet_list_values() -> None:
    assert _array_count([4.0]) == 4
    assert _array_count((0.0,)) == 0
    assert _array_count(None) == 0


def test_media_overlap_counts_exact_reuse_without_emitting_group_ids() -> None:
    report = _media_overlap(
        {"a", "b", "c"},
        {"b", "c"},
        {"a": "person-1", "b": "person-2", "c": "person-3"},
        {"b": "salted-9", "c": "salted-10"},
    )
    assert report == {
        "sample_unique_video_hashes": 2,
        "exact_hashes_found_in_full_release": 2,
        "sample_hash_overlap_fraction": 1.0,
        "sample_groups_mapped_by_exact_media_hash_to_full_release": 2,
        "sample_groups_by_sample_local_contributor_id": 2,
    }
    assert "person-2" not in str(report)
    assert "salted-9" not in str(report)


def test_media_overlap_handles_empty_sample() -> None:
    report = _media_overlap(set(), set(), {}, {})
    assert report["sample_hash_overlap_fraction"] == 0.0
