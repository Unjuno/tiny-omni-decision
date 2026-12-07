import pytest

from scripts.build_avps360_sector_decision_corpus import build_examples, mask_sector


def _rectangle(x0, y0=100, x1=None, y1=200):
    x1 = x0 + 20 if x1 is None else x1
    return [
        [x0, y0, x1, y0, x1, y1, x0, y1],
    ]


def test_sector_mapping_uses_pinned_video_prism_column_order():
    assert mask_sector(_rectangle(950, x1=970), 1920) == 0  # front
    assert mask_sector(_rectangle(1190, x1=1210), 1920) == 7  # front-right


def test_mask_centroid_handles_equirectangular_seam_as_back():
    segmentation = _rectangle(0, x1=10) + _rectangle(1910, x1=1920)

    assert mask_sector(segmentation, 1920) == 4


def test_window_examples_keep_soft_targets_and_report_unlocalized_active_frames():
    videos = {
        "clip": {
            "width": 1920,
            "file_names": [
                "clip/frame000000.jpg",
                "clip/frame000010.jpg",
                "clip/frame000020.jpg",
            ],
        }
    }
    tracks = [
        (
            "clip",
            {
                "source_idx": 2,
                "sound_event_classes": [[0], [0, 1], [0]],
                "segmentations": [_rectangle(950, x1=970), _rectangle(1190, x1=1210), None],
            },
        )
    ]
    windows = {
        "clip:t0000-0005": {
            "recording": "clip",
            "room": "room-a",
            "media_sha256": "a" * 64,
        }
    }

    examples, summary = build_examples(videos, tracks, windows, {"clip:t0000-0005": 7})

    by_class = {example["id"].rsplit("class", 1)[1]: example for example in examples}
    speech = by_class["0"]
    assert speech["feature_row"] == 7
    assert speech["target_probabilities"][0] == pytest.approx(0.5)
    assert speech["target_probabilities"][7] == pytest.approx(0.5)
    assert speech["active_track_class_frames"] == 3
    assert speech["visible_target_frames"] == 2
    assert speech["unlocalized_active_frames"] == 1
    assert summary["unlocalized_active_track_class_frames"] == 1


def test_windows_without_a_feature_row_are_counted_and_reported():
    examples, summary = build_examples(
        videos={
            "clip": {
                "width": 1920,
                "file_names": ["clip/frame000000.jpg"],
            }
        },
        tracks=[(
            "clip",
            {
                "source_idx": 1,
                "sound_event_classes": [[0]],
                "segmentations": [_rectangle(950, x1=970)],
            },
        )],
        windows_by_id={},
        feature_row_by_id={},
    )

    assert examples == []
    assert summary["unmapped_active_class_frames"] == 1
    assert summary["unmapped_active_frames_by_class"]["female_speech"] == 1
