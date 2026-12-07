from __future__ import annotations

import hashlib
import json

import pytest

from scripts.pretrained_reuse.audit_avcaps_train_caption_collisions import (
    CAPTION_FIELDS,
    audit_payload,
    build_multi_positive_index,
    candidate_status,
    collision_summary,
    normalize_caption,
)


def test_normalization_collapses_unicode_case_and_punctuation() -> None:
    assert normalize_caption("Ａ dog, RUNNING!") == "a dog running"
    assert normalize_caption("a DOG running") == "a dog running"


def test_multi_positive_index_keeps_all_clips_and_deduplicates_within_clip() -> None:
    records = {
        "clip-a": {"audio_captions": ["A dog runs.", "a DOG runs!"]},
        "clip-b": {"audio_captions": ["a dog runs"]},
        "clip-c": {"audio_captions": ["a cat sleeps"]},
    }
    index = build_multi_positive_index(records, "audio_captions")
    assert index["a dog runs"] == frozenset({"clip-a", "clip-b"})
    assert len(index) == 2


def test_unannotated_candidate_is_unknown_not_negative() -> None:
    records = {"clip-a": {"audio_captions": ["a dog runs"]}}
    positives = build_multi_positive_index(records, "audio_captions")["a dog runs"]
    assert candidate_status("clip-a", positives) == "positive"
    assert candidate_status("clip-b", positives) == "unknown"


def test_collision_summary_counts_distinct_affected_clips() -> None:
    records = {
        "clip-a": {"audio_captions": ["shared", "shared", "unique-a"]},
        "clip-b": {"audio_captions": ["SHARED!"]},
        "clip-c": {"audio_captions": ["shared"]},
    }
    summary = collision_summary(records, "audio_captions")
    assert summary["caption_keys_shared_across_clips"] == 1
    assert summary["caption_video_associations_for_shared_keys"] == 3
    assert summary["distinct_affected_video_records"] == 3
    assert summary["max_positive_video_count_for_one_caption"] == 3


def test_audit_requires_exact_pinned_train_payload_hash(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = json.dumps(
        {"clip": {field: ["caption"] for field in CAPTION_FIELDS}},
        separators=(",", ":"),
    ).encode()
    monkeypatch.setattr(
        "scripts.pretrained_reuse.audit_avcaps_train_caption_collisions.SOURCE_SHA256",
        hashlib.sha256(payload).hexdigest(),
    )
    result = audit_payload(payload)
    assert result["train_video_records"] == 1
    assert result["raw_caption_text_emitted"] is False
    assert result["caption_fields"]["audio_captions"]["unique_normalized_captions"] == 1


def test_audit_rejects_wrong_payload_hash() -> None:
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        audit_payload(b"{}")


def test_multi_positive_index_rejects_unknown_field_and_malformed_captions() -> None:
    with pytest.raises(ValueError, match="unsupported caption field"):
        build_multi_positive_index({}, "validation_captions")
    with pytest.raises(ValueError, match="list of strings"):
        build_multi_positive_index({"clip": {"audio_captions": [None]}}, "audio_captions")
