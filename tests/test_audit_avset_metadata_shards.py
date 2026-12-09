import json

import pytest

from scripts.pretrained_reuse.audit_avset_metadata_shards import (
    audit_metadata,
    summarize_shard,
)


def _row(video_id="abcdefghijk", **overrides):
    row = {
        "Youtube ID": video_id,
        "Start Time": "1.0",
        "End Time": "11.0",
        "AVC": "0.75",
        "Label": "/m/class_a,/m/class_b",
        "Flag (Sound Separation)": 0,
    }
    row.update(overrides)
    return row


def test_summary_counts_groups_duplicate_rows_and_known_labels():
    records = [_row(), _row(video_id="lmnopqrstuv"), _row()]
    result = summarize_shard(records, {"/m/class_a", "/m/class_b"})
    assert result["rows"] == 3
    assert result["unique_video_groups"] == 2
    assert result["rows_with_reused_video_id"] == 1
    assert result["duplicate_canonical_rows"] == 1
    assert result["invalid_counts"] == {}


def test_summary_flags_bad_time_labels_confidence_and_flags():
    row = _row(
        **{
            "Start Time": "12",
            "End Time": "11",
            "AVC": "1.4",
            "Label": "/m/missing",
            "Flag (Sound Separation)": 2,
            "pseudo-label": {"label": float("nan")},
        }
    )
    result = summarize_shard([row], {"/m/known"})
    assert result["invalid_counts"]["invalid_time_window"] == 1
    assert result["invalid_counts"]["avc_out_of_range"] == 1
    assert result["invalid_counts"]["invalid_sound_separation_flag"] == 1
    assert result["invalid_counts"]["unknown_ontology_label_ids"] == 1
    assert result["invalid_counts"]["invalid_pseudo_label_confidence"] == 1


def test_summary_parses_hms_windows_and_caption_style_labels():
    row = _row(
        **{
            "Start Time": "0:00:33.366",
            "End Time": "0:00:37.954",
            "Label": "A person speaks, then laughs.",
            "Text_Video Confidence": 0.7,
            "pseudo-label": {"Speech": 0.8},
        }
    )
    result = summarize_shard([row], set())
    assert result["duration_seconds"]["median"] == pytest.approx(4.588)
    assert result["caption_text"]["unique_normalized_hashes"] == 1
    assert result["text_video_confidence"]["median"] == 0.7
    assert result["pseudo_label"]["unique_names"] == 1
    assert result["invalid_counts"] == {}


def test_audit_refuses_unpinned_source_files(tmp_path):
    (tmp_path / "avset700k-part00.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="pinned source hash mismatch"):
        audit_metadata(tmp_path)


def test_audit_does_not_write_raw_rows_to_summary():
    rows = [_row(video_id="private-looking-id")]
    summary = summarize_shard(rows, {"/m/class_a", "/m/class_b"})
    serialized = json.dumps(summary)
    assert "private-looking-id" not in serialized
