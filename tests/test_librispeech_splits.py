import pytest

from tiny_omni_decision.librispeech_splits import (
    assert_disjoint_splits,
    assign_speaker_splits,
    keep_one_normalized_target_per_text,
    keep_unique_media_assets,
)


def test_speaker_split_is_deterministic_and_grouped():
    speakers = [f"speaker-{index:03}" for index in range(40)]
    first = assign_speaker_splits(speakers, seed=17)
    assert first == assign_speaker_splits(reversed(speakers), seed=17)
    assert set(first.values()) == {"train", "validation", "sealed_audit"}
    assert len(set(first.values())) == 3


def test_split_assignment_requires_sufficient_independent_speakers():
    with pytest.raises(ValueError, match="ten independent speakers"):
        assign_speaker_splits(["a", "b"], seed=17)


def test_duplicate_normalized_target_is_kept_once_deterministically():
    rows = [
        {
            "sample_id": "a",
            "split": "train",
            "normalized_text": "same words",
            "speaker_id": "speaker-a",
            "media_sha256": "audio-a",
        },
        {
            "sample_id": "b",
            "split": "validation",
            "normalized_text": "SAME   WORDS",
            "speaker_id": "speaker-b",
            "media_sha256": "audio-b",
        },
    ]
    kept, removed = keep_one_normalized_target_per_text(rows, seed=17)
    assert removed == 1
    assert len(kept) == 1
    assert kept[0]["split"] == "train"
    assert kept == keep_one_normalized_target_per_text(reversed(rows), seed=17)[0]


def test_cross_split_speaker_text_and_media_overlap_fail_closed():
    rows = [
        {
            "split": "train",
            "speaker_id": "speaker-a",
            "normalized_text": "first sentence",
            "media_sha256": "audio-a",
        },
        {
            "split": "validation",
            "speaker_id": "speaker-b",
            "normalized_text": "second sentence",
            "media_sha256": "audio-b",
        },
    ]
    assert_disjoint_splits(rows)
    for field, duplicate in (
        ("speaker_id", "speaker-a"),
        ("normalized_text", "first sentence"),
        ("media_sha256", "audio-a"),
    ):
        corrupt = [dict(row) for row in rows]
        corrupt[1][field] = duplicate
        with pytest.raises(ValueError, match=f"{field} overlap"):
            assert_disjoint_splits(corrupt)


def test_duplicate_media_is_deduplicated_and_conflicting_text_rejected():
    rows = [
        {
            "sample_id": "a",
            "split": "validation",
            "normalized_text": "same words",
            "media_sha256": "audio-sha",
        },
        {
            "sample_id": "b",
            "split": "train",
            "normalized_text": "same words",
            "media_sha256": "audio-sha",
        },
    ]
    kept, removed = keep_unique_media_assets(rows, seed=17)
    assert removed == 1
    assert kept[0]["sample_id"] == "b"
    rows[0]["normalized_text"] = "other words"
    with pytest.raises(ValueError, match="conflicting normalized transcripts"):
        keep_unique_media_assets(rows, seed=17)
