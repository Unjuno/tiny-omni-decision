import pytest

from scripts.audit_mavd_site_class_support import audit_rows


def row(site, clip, candidate, audio, video):
    return {
        "sample_id": f"{clip}::{candidate}",
        "group_id": site,
        "clip_id": clip,
        "candidate": candidate,
        "audio_target": audio,
        "video_target": video,
        "target": int(bool(audio) and bool(video)),
    }


def test_counts_unique_positive_clips_by_site_and_preserves_zero_support():
    result = audit_rows([
        row("site-a", "clip-1", "truck", 1, 1),
        row("site-b", "clip-2", "truck", 1, 1),
        row("site-b", "clip-3", "truck", 1, 0),
    ])
    support = result["candidate_support"]["truck"]
    assert support["unique_positive_clips"] == 2
    assert support["positive_clips_by_site"] == {"site-a": 1, "site-b": 1}
    assert support["sites_with_positive_support"] == 2


def test_rejects_duplicate_decision_id():
    item = row("site-a", "clip-1", "car", 1, 1)
    with pytest.raises(ValueError, match="duplicate sample_id"):
        audit_rows([item, item])


def test_rejects_target_not_equal_to_modality_conjunction():
    item = row("site-a", "clip-1", "car", 1, 0)
    item["target"] = 1
    with pytest.raises(ValueError, match="conjunction target mismatch"):
        audit_rows([item])
