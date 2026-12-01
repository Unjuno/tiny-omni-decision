import csv
from pathlib import Path

from scripts.pretrained_reuse.audit_open_images_train_metadata import audit


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_open_images_audit_uses_explicit_labels_and_author_groups(tmp_path: Path) -> None:
    image_fields = ["ImageID", "License", "AuthorProfileURL", "OriginalMD5", "OriginalSize"]
    authors = [f"https://flickr.com/people/u{i}/" for i in range(12)]
    train_rows = [
        {
            "ImageID": f"image{i:02d}",
            "License": "https://creativecommons.org/licenses/by/4.0/",
            "AuthorProfileURL": author,
            "OriginalMD5": f"hash{i:02d}",
            "OriginalSize": "123",
        }
        for i, author in enumerate(authors)
    ]
    # Two records with the same byte-level hash must not enter the fit cohort.
    train_rows[-1]["OriginalMD5"] = train_rows[0]["OriginalMD5"]
    validation_rows = [
        {
            "ImageID": "validation-image",
            "License": "https://creativecommons.org/licenses/by/4.0/",
            "AuthorProfileURL": authors[0],
            "OriginalMD5": "validation-hash",
            "OriginalSize": "100",
        }
    ]
    train_metadata = tmp_path / "train.csv"
    validation_metadata = tmp_path / "validation.csv"
    _write_csv(train_metadata, image_fields, train_rows)
    _write_csv(validation_metadata, image_fields, validation_rows)

    label_rows = []
    for i in range(12):
        label_rows.append(
            {
                "ImageID": f"image{i:02d}",
                "Source": "verification",
                "LabelName": "/class/a",
                "Confidence": "1.0" if i % 2 == 0 else "0.0",
            }
        )
    # Two human sources disagree; this image/class pair must be excluded.
    label_rows.extend(
        [
            {
                "ImageID": "image01",
                "Source": "verification",
                "LabelName": "/class/b",
                "Confidence": "1.0",
            },
            {
                "ImageID": "image01",
                "Source": "crowdsource-verification",
                "LabelName": "/class/b",
                "Confidence": "0.0",
            },
            # Machine labels and missing-label rows are not converted to targets.
            {
                "ImageID": "image02",
                "Source": "machine",
                "LabelName": "/class/c",
                "Confidence": "1.0",
            },
            {
                "ImageID": "image03",
                "Source": "verification",
                "LabelName": "/class/c",
                "Confidence": "0.5",
            },
        ]
    )
    labels = tmp_path / "labels.csv"
    _write_csv(labels, ["ImageID", "Source", "LabelName", "Confidence"], label_rows)
    descriptions = tmp_path / "classes.csv"
    descriptions.write_text("/class/a,Class A\n/class/b,Class B\n", encoding="utf-8")

    result = audit(
        train_metadata,
        validation_metadata,
        labels,
        descriptions,
        seed=17,
        temporary_directory=tmp_path,
    )
    assert result["metadata"]["official_train_validation_author_overlap"] == 1
    assert result["metadata"]["train_duplicate_original_md5_groups"] == 1
    assert result["metadata"]["train_rows_in_duplicate_original_md5_groups"] == 2
    assert result["metadata"]["human_image_label_pairs_with_conflicting_votes_excluded"] == 1
    assert "/class/c" not in result["class_counts"]

    class_a = result["class_counts"]["/class/a"]
    assert class_a["display_name"] == "Class A"
    assert class_a["train_positive_images"] + class_a["validation_positive_images"] == 5
    assert class_a["train_negative_images"] + class_a["validation_negative_images"] == 5
    assert class_a["train_positive_authors"] + class_a["validation_positive_authors"] <= 5
    assert class_a["train_negative_authors"] + class_a["validation_negative_authors"] <= 5
    assert result["metadata"]["train_declared_cc_by_or_cc0_rows"] == 12


def test_open_images_audit_excludes_unapproved_cc_by_2_rows(tmp_path: Path) -> None:
    image_fields = ["ImageID", "License", "AuthorProfileURL", "OriginalMD5", "OriginalSize"]
    train_metadata = tmp_path / "train.csv"
    _write_csv(
        train_metadata,
        image_fields,
        [
            {
                "ImageID": "by2",
                "License": "https://creativecommons.org/licenses/by/2.0/",
                "AuthorProfileURL": "https://flickr.com/people/by2/",
                "OriginalMD5": "by2-hash",
                "OriginalSize": "1",
            },
            {
                "ImageID": "by4",
                "License": "https://creativecommons.org/licenses/by/4.0/",
                "AuthorProfileURL": "https://flickr.com/people/by4/",
                "OriginalMD5": "by4-hash",
                "OriginalSize": "1",
            },
        ],
    )
    validation_metadata = tmp_path / "validation.csv"
    _write_csv(validation_metadata, image_fields, [])
    labels = tmp_path / "labels.csv"
    _write_csv(
        labels,
        ["ImageID", "Source", "LabelName", "Confidence"],
        [
            {"ImageID": "by2", "Source": "verification", "LabelName": "/x", "Confidence": "1"},
            {"ImageID": "by4", "Source": "verification", "LabelName": "/x", "Confidence": "1"},
        ],
    )

    result = audit(
        train_metadata,
        validation_metadata,
        labels,
        seed=17,
        temporary_directory=tmp_path,
    )
    assert result["metadata"]["train_declared_cc_by_or_cc0_rows"] == 1
    class_x = result["class_counts"]["/x"]
    assert class_x["train_positive_images"] + class_x["validation_positive_images"] == 1
