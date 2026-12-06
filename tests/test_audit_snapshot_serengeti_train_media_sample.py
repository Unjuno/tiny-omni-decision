import pytest
from PIL import Image

from scripts.pretrained_reuse.audit_snapshot_serengeti_train_media_sample import (
    build_eligible_events,
    image_url,
    inspect_media,
    select_site_stratified_sample,
)


def _coco():
    return {
        "categories": [{"id": 1, "name": "zebra"}, {"id": 2, "name": "human"}],
        "images": [
            {"id": "im-a", "seq_id": "seq-a", "location": "train", "file_name": "a.jpg"},
            {"id": "im-b", "seq_id": "seq-b", "location": "val", "file_name": "b.jpg"},
        ],
        "annotations": [
            {
                "image_id": "im-a",
                "seq_id": "seq-a",
                "subject_id": "event-a",
                "category_id": 1,
                "location": "train",
            },
            {
                "image_id": "im-b",
                "seq_id": "seq-b",
                "subject_id": "event-b",
                "category_id": 1,
                "location": "val",
            },
        ],
    }


def test_eligible_events_use_only_train_sites_and_require_exact_paths():
    records = build_eligible_events(
        _coco(),
        {"event-a": {"species": {"zebra"}}, "event-b": {"species": {"zebra"}}},
        {"event-a": {"a.jpg"}, "event-b": {"b.jpg"}},
        {"train"},
    )
    assert [row["event_id"] for row in records] == ["event-a"]


def test_human_species_events_are_excluded():
    data = _coco()
    data["annotations"].append(
        {
            "image_id": "im-a",
            "seq_id": "seq-a",
            "subject_id": "event-a",
            "category_id": 2,
            "location": "train",
        }
    )
    records = build_eligible_events(
        data,
        {"event-a": {"species": {"zebra", "human"}}},
        {"event-a": {"a.jpg"}},
        {"train"},
    )
    assert records == []


def test_sample_selection_is_deterministic_and_site_stratified():
    rows = [
        {"event_id": f"{site}-{i}", "site_id": site}
        for site in ("a", "b", "c")
        for i in range(4)
    ]
    first = select_site_stratified_sample(rows, sample_size=6, seed=17)
    assert first == select_site_stratified_sample(rows, sample_size=6, seed=17)
    assert {row["site_id"] for row in first} == {"a", "b", "c"}


def test_image_url_rejects_path_traversal():
    with pytest.raises(ValueError):
        image_url("../outside.jpg")


def test_media_inspection_requires_jpeg_and_valid_bytes():
    from io import BytesIO

    buffer = BytesIO()
    Image.new("RGB", (2, 2)).save(buffer, format="JPEG")
    result = inspect_media(buffer.getvalue(), content_type="image/jpeg")
    assert result["width"] == 2
    with pytest.raises(ValueError):
        inspect_media(buffer.getvalue(), content_type="text/html")
