from scripts.audit_avps360_simultaneous_class_groups import audit_document


def test_counts_only_distinct_visible_cross_class_tracks_and_groups():
    document = r'''{
      "videos": [{"id": 7, "clip_stem": "train_clip", "length": 10}],
      "annotations": [
        {"video_id": 7, "sound_event_classes": [[0], [0], [], [], [], [], [], [], [], []],
         "segmentations": [[1], [1], null, null, null, null, null, null, null, null]},
        {"video_id": 7, "sound_event_classes": [[6], [], [], [], [], [], [], [], [], []],
         "segmentations": [[2], null, null, null, null, null, null, null, null, null]},
        {"video_id": 7, "sound_event_classes": [[4], [], [], [], [], [], [], [], [], []],
         "segmentations": [null, null, null, null, null, null, null, null, null, null]},
        {"video_id": 8, "payload": NOT_JSON_AND_MUST_NOT_BE_DECODED}
      ]
    }'''
    rows = [{"clip": "train_clip", "room": "room-a", "split": "train"}]

    result = audit_document(document, rows)

    assert result["eligible_visible_cross_class_frames"] == 1
    assert result["eligible_visible_cross_class_five_second_windows"] == 1
    assert result["nontrain_annotation_objects_decoded"] == 0
    assert result["nontrain_annotation_objects_raw_scanned"] == 1
    assert result["class_pairs"] == [
        {
            "classes": ["female_speech", "footsteps"],
            "coactive_frames": 1,
            "five_second_windows": 1,
            "recordings": 1,
            "rooms": 1,
        }
    ]


def test_same_track_multiple_labels_do_not_count_as_distinct_sources():
    document = r'''{
      "videos": [{"id": 7, "clip_stem": "train_clip", "length": 1}],
      "annotations": [
        {"video_id": 7, "sound_event_classes": [[0, 1]], "segmentations": [[1]]}
      ]
    }'''
    rows = [{"clip": "train_clip", "room": "room-a", "split": "train"}]

    result = audit_document(document, rows)

    assert result["eligible_visible_cross_class_frames"] == 0
    assert result["class_pairs"] == []


def test_missing_allowlisted_video_fails_closed():
    document = r'''{"videos": [], "annotations": []}'''

    try:
        audit_document(document, [{"clip": "train_clip", "room": "room-a", "split": "train"}])
    except ValueError as error:
        assert "missing video metadata" in str(error)
    else:
        raise AssertionError("expected missing allowlisted video to fail closed")


def test_nontrain_allowlist_and_malformed_frame_labels_fail_closed():
    document = r'''{
      "videos": [{"id": 7, "clip_stem": "train_clip", "length": 1}],
      "annotations": [
        {"video_id": 7, "sound_event_classes": [0], "segmentations": [[1]]}
      ]
    }'''

    try:
        audit_document(document, [{"clip": "train_clip", "room": "room-a", "split": "validation"}])
    except ValueError as error:
        assert "TRAIN allowlist" in str(error)
    else:
        raise AssertionError("expected nontrain allowlist to fail closed")

    try:
        audit_document(document, [{"clip": "train_clip", "room": "room-a", "split": "train"}])
    except ValueError as error:
        assert "per-frame sound-event labels" in str(error)
    else:
        raise AssertionError("expected malformed frame labels to fail closed")
