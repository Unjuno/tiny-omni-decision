import pytest

from scripts.audit_avps360_train_annotations import audit_document


def test_audit_decodes_only_exact_allowlisted_annotation_objects():
    document = r'''{
      "videos": [
        {"id": 7, "clip_stem": "train_clip", "length": 1},
        {"id": 8, "clip_stem": "other_clip", "length": 1}
      ],
      "annotations": [
        {"video_id": 7, "sound_event_classes": [[0]], "segmentations": [[1]]},
        {"video_id": 8, "payload": NOT_JSON_AND_MUST_NOT_BE_DECODED}
      ]
    }'''

    result = audit_document(document, [{"clip": "train_clip", "split": "train"}])

    assert result["matched_video_count"] == 1
    assert result["person_tracks"] == 1
    assert result["active_frames_by_class"]["female_speech"] == 1
    assert result["non_allowlisted_annotation_items_decoded"] == 0
    assert result["non_allowlisted_annotation_items_raw_scanned"] == 1
    assert result["mask_based_candidate_generation_allowed"] is False


def test_audit_fails_closed_when_any_allowlisted_recording_is_missing():
    document = r'''{"videos": [], "annotations": []}'''

    with pytest.raises(ValueError, match="missing AVPS video metadata"):
        audit_document(document, [{"clip": "train_clip", "split": "train"}])


def test_audit_rejects_unknown_sound_event_class():
    document = r'''{
      "videos": [{"id": 7, "clip_stem": "train_clip", "length": 1}],
      "annotations": [
        {"video_id": 7, "sound_event_classes": [[99]], "segmentations": [[1]]}
      ]
    }'''

    with pytest.raises(ValueError, match="unknown or malformed"):
        audit_document(document, [{"clip": "train_clip", "split": "train"}])


def test_audit_rejects_misaligned_frame_labels_and_masks():
    document = r'''{
      "videos": [{"id": 7, "clip_stem": "train_clip", "length": 1}],
      "annotations": [
        {"video_id": 7, "sound_event_classes": [[0, 1]], "segmentations": []}
      ]
    }'''

    with pytest.raises(ValueError, match="different frame counts"):
        audit_document(document, [{"clip": "train_clip", "split": "train"}])
