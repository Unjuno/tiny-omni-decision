from __future__ import annotations

import csv

import pytest

from scripts.pretrained_reuse.audit_avmit_annotations import audit_annotations


def _write_csv(path, fieldnames, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _ratings_row(filename, *, location="training", votes=(0, 0, 3), label="barking"):
    return {
        "filename": filename,
        "r1": str(votes[0]),
        "r2": str(votes[1]),
        "r3": str(votes[2]),
        "AVMIT_label": label,
        "MIT_label": "dog",
        "video_location": location,
        "tfrecord_filename": "ignored.tfrecord",
    }


def test_audit_excludes_public_test_and_source_validation_before_labels(tmp_path):
    ratings = tmp_path / "ratings.csv"
    test_manifest = tmp_path / "test.csv"
    _write_csv(
        test_manifest,
        ["filename", "AVMIT_label", "MIT_label", "video_location"],
        [{"filename": "test/test-1.mp4", "AVMIT_label": "SECRET", "MIT_label": "SECRET"}],
    )
    _write_csv(
        ratings,
        ["filename", "r1", "r2", "r3", "AVMIT_label", "MIT_label", "video_location"],
        [
            _ratings_row("test/test-1.mp4", votes=("bad", "bad", "bad"), label="SECRET"),
            _ratings_row(
                "validation/val-1.mp4", location="validation", votes=("bad", "bad", "bad")
            ),
            _ratings_row("class/train-1.mp4"),
        ],
    )

    result = audit_annotations(ratings, test_manifest, seed=17)

    assert result["source_rows"]["test_rows_excluded_before_vote_or_label_access"] == 1
    assert result["source_rows"]["source_validation_rows_skipped_before_labels"] == 1
    assert result["isolation"]["test_ratings_loaded_or_aggregated"] is False
    assert "SECRET" not in str(result)
    assert result["source_rows"]["source_training_rows_audited"] == 1


def test_candidate_split_is_deterministic_and_groups_filename_stems(tmp_path):
    ratings = tmp_path / "ratings.csv"
    test_manifest = tmp_path / "test.csv"
    _write_csv(test_manifest, ["filename"], [{"filename": "test/test.mp4"}])
    rows = [
        _ratings_row("class_a/shared-id.mp4", label="barking"),
        _ratings_row("class_b/shared-id.webm", label="barking"),
        *[_ratings_row(f"class/item-{index}.mp4", label="frying") for index in range(40)],
        _ratings_row("test/test.mp4", votes=("invalid", "invalid", "invalid")),
    ]
    _write_csv(
        ratings,
        ["filename", "r1", "r2", "r3", "AVMIT_label", "MIT_label", "video_location"],
        rows,
    )

    first = audit_annotations(ratings, test_manifest, seed=17)
    second = audit_annotations(ratings, test_manifest, seed=17)

    assert first == second
    assert first["video_identity"]["filename_stem_groups"] == 41
    assert first["video_identity"]["cross_directory_basename_collision_groups"] == 1
    assert first["candidate_split_preview"]["identity_group_overlap"] == 0


def test_moments_youtube_offsets_share_one_source_group(tmp_path):
    ratings = tmp_path / "ratings.csv"
    test_manifest = tmp_path / "test.csv"
    _write_csv(test_manifest, ["filename"], [{"filename": "test/test.mp4"}])
    rows = [
        _ratings_row("barking/yt-zxQfALnTdfc_35.mp4"),
        _ratings_row("giggling/yt-zxQfALnTdfc_56.mp4", label="giggling"),
        *[_ratings_row(f"class/other-{index}.mp4") for index in range(20)],
        _ratings_row("test/test.mp4", votes=("invalid", "invalid", "invalid")),
    ]
    _write_csv(
        ratings,
        ["filename", "r1", "r2", "r3", "AVMIT_label", "MIT_label", "video_location"],
        rows,
    )

    result = audit_annotations(ratings, test_manifest, seed=17)

    assert result["video_identity"]["source_group_proxy_groups"] == 21
    assert result["video_identity"]["youtube_source_ids_detected"] == 1
    assert result["video_identity"]["rows_with_parsed_youtube_source_id"] == 2
    assert result["candidate_split_preview"]["identity_group_overlap"] == 0


@pytest.mark.parametrize("votes", [(0, 0, 0), (-1, 1, 3), (2, 2, 2)])
def test_invalid_vote_counts_fail_closed(tmp_path, votes):
    ratings = tmp_path / "ratings.csv"
    test_manifest = tmp_path / "test.csv"
    _write_csv(test_manifest, ["filename"], [{"filename": "test/test.mp4"}])
    _write_csv(
        ratings,
        ["filename", "r1", "r2", "r3", "AVMIT_label", "MIT_label", "video_location"],
        [_ratings_row("class/train.mp4", votes=votes), _ratings_row("test/test.mp4")],
    )

    with pytest.raises(ValueError, match="sum to 3"):
        audit_annotations(ratings, test_manifest)


def test_missing_public_test_id_fails_closed(tmp_path):
    ratings = tmp_path / "ratings.csv"
    test_manifest = tmp_path / "test.csv"
    _write_csv(test_manifest, ["filename"], [{"filename": "test/missing.mp4"}])
    _write_csv(
        ratings,
        ["filename", "r1", "r2", "r3", "AVMIT_label", "MIT_label", "video_location"],
        [_ratings_row("class/train.mp4")],
    )

    with pytest.raises(ValueError, match="test manifest IDs missing"):
        audit_annotations(ratings, test_manifest)
