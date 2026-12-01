from scripts.pretrained_reuse.build_mavd_av_decision_task import (
    build_decision_records,
    leave_one_site_out,
)


def _video_row(clip, location, label, *, subset="mavd", visibility="1.0"):
    return {
        "filename": clip,
        "location_id": location,
        "subset": subset,
        "label": label,
        "visibility": visibility,
    }


def test_decision_target_is_audio_video_intersection_and_mavd_filtered():
    metadata = [
        {"file": "rivera0922_00.wav", "latitude": "-34.90", "longitude": "-56.14"},
        {"file": "acevedo0103_00.wav", "latitude": "-34.91", "longitude": "-56.16"},
        {"file": "templete0103_00.wav", "latitude": "-34.92", "longitude": "-56.17"},
    ]
    video = [
        _video_row("rivera0922_00_0", "rivera0922", "car"),
        _video_row("rivera0922_00_0", "rivera0922", "bus"),
        _video_row("rivera0922_00_1", "rivera0922", "car", visibility="0.0"),
        _video_row("other_00_0", "other", "truck", subset="TAU"),
    ]
    audio = [
        {"filename": "rivera0922_00_0", "label": "car"},
        {"filename": "rivera0922_00_0", "label": "truck"},
        {"filename": "other_00_0", "label": "truck"},
    ]
    records = build_decision_records(video, audio, metadata)
    by_candidate = {row["candidate"]: row for row in records if row["clip_id"].endswith("_0")}
    assert by_candidate["car"]["target"] == 1
    assert by_candidate["car"]["audio_target"] == 1
    assert by_candidate["car"]["video_target"] == 1
    assert by_candidate["bus"]["target"] == 0
    assert by_candidate["bus"]["video_target"] == 1
    assert by_candidate["truck"]["target"] == 0
    assert by_candidate["truck"]["audio_target"] == 1
    assert len(records) == 8
    assert all(row["group_id"] == "-34.90,-56.14" for row in records)


def test_rivera_day_ids_resolve_to_same_physical_group_and_folds_are_closed():
    metadata = [
        {"file": "rivera0922_00.wav", "latitude": "-34.90", "longitude": "-56.14"},
        {"file": "rivera0923_00.wav", "latitude": "-34.90", "longitude": "-56.14"},
        {"file": "acevedo0103_00.wav", "latitude": "-34.91", "longitude": "-56.16"},
        {"file": "templete0103_00.wav", "latitude": "-34.92", "longitude": "-56.17"},
    ]
    video = [
        _video_row("rivera0922_00_0", "rivera0922", "car"),
        _video_row("rivera0923_00_0", "rivera0923", "bus"),
        _video_row("acevedo0103_00_0", "acevedo0103", "truck"),
        _video_row("templete0103_00_0", "templete0103", "motorbike"),
    ]
    records = build_decision_records(video, [], metadata)
    rivera_groups = {row["group_id"] for row in records if row["location_id"].startswith("rivera")}
    assert rivera_groups == {"-34.90,-56.14"}

    folds = leave_one_site_out(records)
    assert len(folds) == 3
    held_out = [sample_id for fold in folds for sample_id in fold["validation_sample_ids"]]
    assert sorted(held_out) == sorted(row["sample_id"] for row in records)
    for fold in folds:
        train_ids = set(fold["train_sample_ids"])
        validation_ids = set(fold["validation_sample_ids"])
        assert train_ids.isdisjoint(validation_ids)


def test_leave_one_site_out_rejects_too_few_independent_groups():
    records = [
        {"sample_id": "a", "group_id": "site-1"},
        {"sample_id": "b", "group_id": "site-2"},
    ]
    try:
        leave_one_site_out(records)
    except ValueError as exc:
        assert "three independent physical sites" in str(exc)
    else:
        raise AssertionError("expected a small group count to fail closed")
