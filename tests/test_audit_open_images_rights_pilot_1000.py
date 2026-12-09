import csv

import pytest

from scripts.pretrained_reuse.audit_open_images_rights_pilot_1000 import audit


def _fixture(tmp_path):
    records = [
        {"ImageID": f"image-{index}", "AuthorProfileURL": f"author-{index}"}
        for index in range(1000)
    ]
    prior = {
        "id": "open-images-train-rights-pilot-100-20261208",
        "media_downloaded": False,
        "fit_admitted": False,
        "results": [
            {"ImageID": f"image-{index}", "result": "page_shows_cc_by_2"} for index in range(100)
        ],
    }
    full_sample = {"seed": 17, "sample_size": 1000, "media_downloaded": False, "records": records}
    incremental = {
        "seed": 17,
        "sample_size": 900,
        "media_downloaded": False,
        "records": records[100:],
    }
    page_results = [
        {"ImageID": f"image-{index}", "result": "page_shows_cc_by_2"} for index in range(100, 1000)
    ]
    labels = tmp_path / "labels.csv"
    with labels.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["ImageID", "Source", "LabelName", "Confidence"])
        writer.writerows(
            [[f"image-{index}", "verification", "/class-a", index % 2] for index in range(1000)]
        )
    return prior, full_sample, incremental, page_results, labels


def test_aggregates_fixed_uploader_disjoint_sample_and_verified_labels(tmp_path):
    rights, support = audit(*_fixture(tmp_path))

    assert rights["selection"]["unique_image_ids"] == 1000
    assert rights["selection"]["unique_uploader_groups"] == 1000
    assert rights["page_results"] == {"page_shows_cc_by_2": 1000}
    assert rights["fit_admitted"] is False
    assert support["scope"]["verified_image_class_rows"] == 1000
    assert (
        support["class_support"]["classes_meeting_positive_and_negative_floor_per_split"]["5"] == 1
    )
    assert support["scope"]["pixels_or_media_accessed"] is False


def test_rejects_incremental_results_that_do_not_match_the_sample_tail(tmp_path):
    fixture = list(_fixture(tmp_path))
    fixture[3][0] = {"ImageID": "outside-cohort", "result": "page_shows_cc_by_2"}

    with pytest.raises(ValueError, match="do not exactly match"):
        audit(*fixture)


def test_rejects_duplicate_uploader_group(tmp_path):
    fixture = list(_fixture(tmp_path))
    fixture[1]["records"][1]["AuthorProfileURL"] = fixture[1]["records"][0]["AuthorProfileURL"]

    with pytest.raises(ValueError, match="duplicate AuthorProfileURL"):
        audit(*fixture)
