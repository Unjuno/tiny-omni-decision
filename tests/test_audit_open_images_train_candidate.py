import csv
import json

from scripts.pretrained_reuse.audit_open_images_train_candidate import audit


def _write_csv(path, fieldnames, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_audit_uses_human_verification_and_deduplicates_source_assets(tmp_path):
    metadata = tmp_path / "images.csv"
    labels = tmp_path / "labels.csv"
    classes = tmp_path / "classes.csv"
    _write_csv(
        metadata,
        [
            "ImageID",
            "Subset",
            "OriginalURL",
            "OriginalLandingURL",
            "License",
            "OriginalMD5",
            "AuthorProfileURL",
        ],
        [
            {
                "ImageID": "0002",
                "Subset": "train",
                "OriginalURL": "https://images.invalid/2.jpg",
                "OriginalLandingURL": "https://flickr.invalid/photo/2",
                "License": "https://creativecommons.org/licenses/by/2.0/",
                "OriginalMD5": "same-md5",
                "AuthorProfileURL": "https://flickr.invalid/people/a/",
            },
            {
                "ImageID": "0001",
                "Subset": "train",
                "OriginalURL": "https://images.invalid/1.jpg",
                "OriginalLandingURL": "https://flickr.invalid/photo/1",
                "License": "https://creativecommons.org/licenses/by/2.0/",
                "OriginalMD5": "same-md5",
                "AuthorProfileURL": "https://flickr.invalid/people/a",
            },
            {
                "ImageID": "0003",
                "Subset": "train",
                "OriginalURL": "https://images.invalid/3.jpg",
                "OriginalLandingURL": "https://flickr.invalid/photo/3",
                "License": "https://creativecommons.org/licenses/by/2.0/",
                "OriginalMD5": "different-md5",
                "AuthorProfileURL": "https://flickr.invalid/people/b",
            },
        ],
    )
    _write_csv(
        labels,
        ["ImageID", "Source", "LabelName", "Confidence"],
        [
            {"ImageID": "0001", "Source": "verification", "LabelName": "/m/cat", "Confidence": "1"},
            {"ImageID": "0002", "Source": "verification", "LabelName": "/m/cat", "Confidence": "1"},
            {"ImageID": "0003", "Source": "verification", "LabelName": "/m/cat", "Confidence": "0"},
            {
                "ImageID": "0003",
                "Source": "crowdsource-verification",
                "LabelName": "/m/dog",
                "Confidence": "1",
            },
        ],
    )
    _write_csv(
        classes,
        ["LabelName", "DisplayName"],
        [{"LabelName": "/m/cat", "DisplayName": "Cat"}],
    )

    result = audit(metadata, labels, classes)

    assert result["metadata"]["rows"] == 3
    assert result["metadata"]["unique_source_asset_keys"] == 2
    assert result["metadata"]["candidate_cc_by_or_cc0_rows"] == 3
    assert result["metadata"]["unique_uploader_profile_groups"] == 2
    assert result["metadata"]["images_missing_uploader_profile"] == 0
    assert result["labels"]["rows_by_source"] == {
        "crowdsource-verification": 1,
        "verification": 3,
    }
    assert result["labels"]["human_verified_unique_image_class_rows"] == 3
    assert result["labels"]["classes_passing_200_positive_and_200_negative_source_groups"] == 0
    cat = result["labels"]["top_classes_by_minimum_source_group_support"][0]
    assert cat["class_name"] == "Cat"
    assert cat["cc_by_or_cc0_positive_source_groups"] == 1
    assert cat["cc_by_or_cc0_negative_source_groups"] == 1
    assert result["scope"]["publisher_validation_test_and_project_sealed_audit_opened"] is False


def test_report_is_json_serializable(tmp_path):
    metadata = tmp_path / "images.csv"
    labels = tmp_path / "labels.csv"
    classes = tmp_path / "classes.csv"
    _write_csv(
        metadata,
        [
            "ImageID",
            "Subset",
            "OriginalLandingURL",
            "License",
            "OriginalMD5",
            "AuthorProfileURL",
        ],
        [
            {
                "ImageID": "0001",
                "Subset": "train",
                "OriginalLandingURL": "https://flickr.invalid/photo/1/",
                "License": "https://creativecommons.org/licenses/by/4.0/",
                "OriginalMD5": "",
                "AuthorProfileURL": "https://flickr.invalid/people/a",
            }
        ],
    )
    _write_csv(labels, ["ImageID", "Source", "LabelName", "Confidence"], [])
    _write_csv(
        classes,
        ["LabelName", "DisplayName"],
        [{"LabelName": "/m/cat", "DisplayName": "Cat"}],
    )

    report = audit(metadata, labels, classes)

    assert json.loads(json.dumps(report))["schema_version"] == 1
