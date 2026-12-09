from scripts.pretrained_reuse.audit_open_images_person_excluded_support import (
    collect_verified_labels,
    summarize_support,
    uploader_split,
)


def test_uploader_split_is_deterministic():
    assert uploader_split("https://example.org/uploader") == uploader_split(
        "https://example.org/uploader"
    )
    assert uploader_split("https://example.org/uploader") in {"train", "validation"}


def test_person_negative_filter_counts_only_explicit_verified_negatives():
    train_uploaders = [
        f"author-{index}" for index in range(100) if uploader_split(f"author-{index}") == "train"
    ][:3]
    sample = [
        {"ImageID": f"train-{index}", "AuthorProfileURL": uploader}
        for index, uploader in enumerate(train_uploaders)
    ]
    ids = {row["ImageID"] for row in sample}
    person, target = "/person", "/target"
    verified = {
        sample[0]["ImageID"]: {person: 1, target: 1},
        sample[1]["ImageID"]: {person: 0, target: 1},
        sample[2]["ImageID"]: {target: 0},
    }
    result = summarize_support(
        sample_records=sample,
        rights_rows=[{"ImageID": image_id, "result": "page_shows_cc_by_2"} for image_id in ids],
        verified=verified,
        class_ids=dict.fromkeys(
            ("House", "Plant", "Tree", "Vehicle", "Clothing", "Footwear", "Building"),
            target,
        ),
        person_class_id=person,
    )

    assert result["person_label_status"]["train"] == {
        "verified_positive": 1,
        "verified_negative": 1,
        "unknown": 1,
    }
    assert result["targets"]["House"]["train"]["all_rights_eligible"]["positive"] == 2
    assert result["targets"]["House"]["train"]["person_verified_negative"]["positive"] == 1
    assert result["targets"]["House"]["validation"]["person_verified_negative"]["positive"] == 0


def test_conflicting_verification_labels_fail_closed():
    rows = [
        {"ImageID": "image", "Source": "verification", "LabelName": "/person", "Confidence": "0"},
        {"ImageID": "image", "Source": "verification", "LabelName": "/person", "Confidence": "1"},
    ]
    try:
        collect_verified_labels(rows, allowed_image_ids={"image"}, candidate_label_ids={"/person"})
    except ValueError as error:
        assert "conflicting" in str(error)
    else:
        raise AssertionError("conflicting labels must be rejected")
