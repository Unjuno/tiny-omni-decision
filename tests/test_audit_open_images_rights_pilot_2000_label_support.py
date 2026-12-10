from __future__ import annotations

import csv

import pytest

from scripts.pretrained_reuse.audit_open_images_rights_pilot_2000_label_support import (
    audit_label_support,
)


def _fixtures(tmp_path):
    records = [
        {"ImageID": f"img-{i}", "AuthorProfileURL": f"profile-{i}"}
        for i in range(2000)
    ]
    full = {"seed": 17, "sample_size": 2000, "records": records, "media_downloaded": False}
    first_sample = {
        "seed": 17,
        "sample_size": 1000,
        "records": records[:1000],
        "media_downloaded": False,
    }
    second_sample = {
        "seed": 17,
        "sample_size": 1000,
        "records": records[1000:],
        "media_downloaded": False,
    }
    first_results = {
        "media_downloaded": False,
        "results": [
            {"ImageID": f"img-{i}", "result": "page_shows_cc_by_2"}
            for i in range(1000)
        ],
    }
    second_results = {
        "media_downloaded": False,
        "sample_input": {
            "sha256": "57ccdfd7b1f27de722dd1a7c5dec1aa465a929823a47b9257eb9354cef70582b"
        },
        "results": [
            {
                "ImageID": f"img-{i + 1000}",
                "result": "page_shows_cc_by_2" if i < 624 else "unavailable_landing_page",
            }
            for i in range(1000)
        ],
    }
    rights_aggregate = {
        "fit_admitted": False,
        "media_downloaded": False,
        "selection": {
            "full_sample_sha256": "a592fdeda44d59be947fa2df4f9c791c6920f4e99913a47f95b7bd4de1099ff1"
        },
        "page_results": {
            "page_shows_cc_by_2": 1624,
            "unavailable_landing_page": 376,
        },
    }
    labels_path = tmp_path / "labels.csv"
    with labels_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["ImageID", "Source", "LabelName", "Confidence"])
        writer.writerows(
            [
                ["img-0", "verification", "/animal", 1],
                ["img-0", "verification", "/vehicle", 0],
                ["img-1000", "verification", "/animal", 0],
                ["img-1999", "human", "/ignored", 1],
            ]
        )
    return (
        full,
        first_sample,
        first_results,
        second_sample,
        second_results,
        rights_aggregate,
        labels_path,
    )


def test_counts_explicit_train_labels_only_and_never_admits_source(tmp_path):
    result = audit_label_support(*_fixtures(tmp_path))

    assert result["cohort"]["current_page_cc_by_2_candidates"] == 1624
    assert result["cohort"]["verified_label_images"] == 2
    assert result["cohort"]["verified_image_class_rows"] == 3
    assert (
        result["class_support"]["classes_with_positive_and_explicit_negative_in_both_splits"]
        == 0
    )
    assert result["scope"]["validation_or_test_annotations_accessed"] is False


def test_missing_label_is_not_counted_as_negative(tmp_path):
    result = audit_label_support(*_fixtures(tmp_path))
    animal = next(
        row for row in result["class_support"]["classes"] if row["label_name"] == "/animal"
    )

    assert animal["train_positive"] + animal["validation_positive"] == 1
    assert animal["train_explicit_negative"] + animal["validation_explicit_negative"] == 1


def test_rejects_mismatched_page_sample_order(tmp_path):
    fixtures = list(_fixtures(tmp_path))
    fixtures[4]["results"][0]["ImageID"] = "outside"

    with pytest.raises(ValueError, match="second cohort"):
        audit_label_support(*fixtures)
