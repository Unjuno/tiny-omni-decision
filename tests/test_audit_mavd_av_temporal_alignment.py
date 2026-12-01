from scripts.pretrained_reuse.audit_mavd_av_temporal_alignment import (
    audit_temporal_alignment,
)


def _video(clip, label, time, *, subset="mavd", visibility="1.0"):
    return {
        "filename": clip,
        "label": label,
        "time": str(time),
        "subset": subset,
        "visibility": visibility,
    }


def _audio(clip, label, start, end, *, non_identifiable="0"):
    return {
        "filename": clip,
        "label": label,
        "start": str(start),
        "end": str(end),
        "non_identifiable_vehicle_sound": non_identifiable,
    }


def test_temporal_audit_distinguishes_clip_presence_from_observed_overlap():
    report = audit_temporal_alignment(
        [
            _video("clip-a", "car", 1.5),
            _video("clip-b", "bus", 8.0),
            _video("tau-clip", "truck", 1.0, subset="tau"),
        ],
        [
            _audio("clip-a", "car", 1.0, 2.0, non_identifiable="1"),
            _audio("clip-b", "bus", 2.0, 3.0),
            _audio("tau-clip", "truck", 0.0, 2.0),
        ],
    )
    assert report["mavd_video_clip_count"] == 2
    assert report["selected_audio_class_rows"] == 2
    assert report["selected_audio_non_identifiable_rows"] == 1
    assert (
        report["per_class"]["car"]["both_present_with_observed_frame_inside_audio_interval"]
        == 1
    )
    assert (
        report["per_class"]["bus"]["both_present_without_observed_frame_inside_audio_interval"]
        == 1
    )
    assert report["per_class"]["truck"]["both_present_same_clip"] == 0


def test_temporal_audit_rejects_reversed_audio_intervals():
    try:
        audit_temporal_alignment(
            [_video("clip-a", "car", 1.5)], [_audio("clip-a", "car", 3.0, 2.0)]
        )
    except ValueError as exc:
        assert "ends before it starts" in str(exc)
    else:
        raise AssertionError("expected invalid annotation interval to fail")
