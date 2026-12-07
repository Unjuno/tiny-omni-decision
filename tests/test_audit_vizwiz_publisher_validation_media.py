from __future__ import annotations

from scripts.audit_vizwiz_publisher_validation_media import summarize_media_overlap


def test_media_overlap_uses_hashes_not_filenames() -> None:
    validation = {
        "val-a.jpg": "same-bytes",
        "val-b.jpg": "new-bytes",
        "val-c.jpg": "same-bytes",
    }
    train = {"train-other-name.jpg": "same-bytes", "train-b.jpg": "train-only"}

    result = summarize_media_overlap(validation, train)

    assert result == {
        "validation_files": 3,
        "validation_unique_media_assets": 2,
        "validation_files_with_train_media_hash": 2,
        "validation_unique_media_hashes_in_train": 1,
        "pixels_extracted_to_disk": False,
    }
