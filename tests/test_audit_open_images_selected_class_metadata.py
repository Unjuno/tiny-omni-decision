import csv
from pathlib import Path

from scripts.pretrained_reuse.audit_open_images_selected_class_metadata import audit


def _write(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_selected_class_audit_excludes_overlap_duplicates_and_conflicts(tmp_path: Path) -> None:
    train_fields = ["ImageID", "License", "AuthorProfileURL", "OriginalMD5"]
    lic = "https://creativecommons.org/licenses/by/2.0/"
    train_rows = [
        {
            "ImageID": "i1",
            "License": lic,
            "AuthorProfileURL": "author-overlap",
            "OriginalMD5": "h1",
        },
        {"ImageID": "i2", "License": lic, "AuthorProfileURL": "author-a", "OriginalMD5": "dup"},
        {"ImageID": "i3", "License": lic, "AuthorProfileURL": "author-b", "OriginalMD5": "dup"},
        {"ImageID": "i4", "License": lic, "AuthorProfileURL": "author-c", "OriginalMD5": "h4"},
        {"ImageID": "i5", "License": lic, "AuthorProfileURL": "author-e", "OriginalMD5": "h5"},
        {
            "ImageID": "i6",
            "License": lic,
            "AuthorProfileURL": "author-f",
            "OriginalMD5": "cross-md5",
        },
        {"ImageID": "i7", "License": lic, "AuthorProfileURL": "author-g", "OriginalMD5": "h7"},
    ]
    train = tmp_path / "train.csv"
    _write(train, train_fields, train_rows)
    official_val = tmp_path / "official-val.csv"
    _write(
        official_val,
        ["ImageID", "AuthorProfileURL", "OriginalMD5"],
        [
            {"ImageID": "v1", "AuthorProfileURL": "author-overlap", "OriginalMD5": ""},
            {"ImageID": "v2", "AuthorProfileURL": "author-val", "OriginalMD5": "cross-md5"},
            {"ImageID": "i7", "AuthorProfileURL": "author-val-id", "OriginalMD5": "val-hash"},
        ],
    )
    labels = tmp_path / "labels.csv"
    _write(
        labels,
        ["ImageID", "Source", "LabelName", "Confidence"],
        [
            {"ImageID": "i1", "Source": "verification", "LabelName": "/apple", "Confidence": "1"},
            {"ImageID": "i2", "Source": "verification", "LabelName": "/apple", "Confidence": "1"},
            {"ImageID": "i3", "Source": "verification", "LabelName": "/apple", "Confidence": "0"},
            {"ImageID": "i4", "Source": "verification", "LabelName": "/apple", "Confidence": "0"},
            {
                "ImageID": "i4",
                "Source": "crowdsource-verification",
                "LabelName": "/apple",
                "Confidence": "1",
            },
            {"ImageID": "i4", "Source": "machine", "LabelName": "/apple", "Confidence": "1"},
            {"ImageID": "i5", "Source": "verification", "LabelName": "/apple", "Confidence": "1"},
            {"ImageID": "i6", "Source": "verification", "LabelName": "/apple", "Confidence": "0"},
            {"ImageID": "i7", "Source": "verification", "LabelName": "/apple", "Confidence": "1"},
        ],
    )
    descriptions = tmp_path / "classes.csv"
    descriptions.write_text("/apple,Apple\n", encoding="utf-8")

    first = audit(train, official_val, labels, descriptions, seed=17, target_class_names={"apple"})
    second = audit(train, official_val, labels, descriptions, seed=17, target_class_names={"apple"})
    assert first == second
    assert first["metadata"]["official_train_validation_author_overlap"] == 1
    assert first["metadata"]["train_duplicate_original_md5_groups"] == 1
    assert first["metadata"]["conflicting_human_vote_pairs_excluded"] == 1
    assert first["metadata"]["image_label_pairs_excluded_for_official_author_overlap"] == 1
    assert first["metadata"]["image_label_pairs_excluded_for_duplicate_md5"] == 2
    assert first["metadata"]["official_train_validation_image_id_overlap"] == 1
    assert first["metadata"]["official_train_validation_original_md5_overlap"] == 1
    assert first["metadata"]["image_label_pairs_excluded_for_cross_split_media_identity"] == 2
    assert first["metadata"]["eligible_image_label_pairs"] == 1
    assert (
        first["class_counts"]["Apple"]["train_positive_images"]
        + first["class_counts"]["Apple"]["validation_positive_images"]
    ) == 1
    assert (
        sum(
            first["class_counts"]["Apple"][f"{split}_{polarity}_images"]
            for split in ("train", "validation")
            for polarity in ("positive", "negative")
        )
        == 1
    )
