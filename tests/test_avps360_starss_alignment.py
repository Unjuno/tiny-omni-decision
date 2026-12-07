import pytest

from scripts.verify_avps360_starss_source_alignment import verify_alignment


def test_alignment_requires_exact_tick_class_and_scene_local_source_id():
    videos = {
        3: {
            "clip_stem": "room_a_clip_1",
            "file_names": ["room_a_clip_1/frame000000.jpg", "room_a_clip_1/frame000010.jpg"],
        }
    }
    tracks = [
        {
            "video_id": 3,
            "source_idx": 2,
            "sound_event_classes": [[0], [1]],
            "segmentations": [["mask0"], ["mask1"]],
        }
    ]
    audio_rows = {"room_a_clip_1": [(0, 0, 2), (10, 1, 2)]}

    result = verify_alignment(videos, tracks, audio_rows)

    assert result["sound_class_track_frames"] == 2
    assert result["exact_100ms_tick_class_source_matches"] == 2
    assert result["unmatched_avps_class_track_frames"] == 0
    assert result["exact_match_rate"] == 1.0


@pytest.mark.parametrize(
    "audio_rows",
    [
        {"room_a_clip_1": [(1, 0, 2)]},  # Same second, different 100 ms tick.
        {"room_a_clip_1": [(0, 0, 3)]},  # Same tick and class, different source.
        {"room_a_clip_1": [(0, 1, 2)]},  # Same tick and source, different class.
    ],
)
def test_alignment_does_not_round_or_drop_source_and_class(audio_rows):
    videos = {
        3: {"clip_stem": "room_a_clip_1", "file_names": ["room_a_clip_1/frame000000.jpg"]}
    }
    tracks = [
        {
            "video_id": 3,
            "source_idx": 2,
            "sound_event_classes": [[0]],
            "segmentations": [["mask0"]],
        }
    ]

    result = verify_alignment(videos, tracks, audio_rows)

    assert result["exact_100ms_tick_class_source_matches"] == 0
    assert result["unmatched_avps_class_track_frames"] == 1
    assert result["same_second_tolerance_or_rounding_used"] is False


def test_alignment_rejects_track_outside_allowlisted_video_ids():
    with pytest.raises(ValueError, match="outside the training allowlist"):
        verify_alignment(
            videos={1: {"clip_stem": "train_clip", "file_names": ["train_clip/frame000000.jpg"]}},
            tracks=[
                {
                    "video_id": 2,
                    "source_idx": 1,
                    "sound_event_classes": [[0]],
                    "segmentations": [["mask"]],
                }
            ],
            audio_rows={"train_clip": []},
        )
