import pytest

from scripts.acquire_perception_mcqa_video_media import sha256_ids
from scripts.audit_perception_mcqa_data_quality import SOURCE_REVISION
from scripts.extract_perception_mcqa_video_features import (
    select_feature_records,
    validate_feature_manifest,
)


def _manifest():
    train = {
        "split": "train",
        "video_id": "video_1",
        "media_path": "C:/media/train/video_1.mp4",
        "media_sha256": "a" * 64,
        "media_bytes": 123,
    }
    validation = {
        "split": "validation",
        "video_id": "video_2",
        "media_path": "D:/media/validation/video_2.mp4",
        "media_sha256": "b" * 64,
        "media_bytes": 456,
    }
    return {
        "format": "perception_test_video_text_feature_manifest_v1",
        "source_revision": SOURCE_REVISION,
        "counts": {"train": {"videos": 1}, "validation": {"videos": 1}},
        "video_id_list_sha256_sorted": {
            "train": sha256_ids({"video_1"}),
            "validation": sha256_ids({"video_2"}),
        },
        "records": [train, validation],
    }


def test_feature_manifest_accepts_disjoint_media_groups():
    assert len(validate_feature_manifest(_manifest())) == 2


def test_video_feature_smoke_selects_one_video_per_split():
    records = validate_feature_manifest(_manifest())
    selected = select_feature_records(records, smoke=True)
    assert [row["split"] for row in selected] == ["train", "validation"]
    assert len(select_feature_records(records, smoke=False)) == 2


def test_video_feature_smoke_fails_closed_if_a_split_is_missing():
    with pytest.raises(ValueError, match="validation split"):
        select_feature_records([{"split": "train", "video_id": "video_1"}], smoke=True)


@pytest.mark.parametrize("mutation", ["group_overlap", "media_overlap", "count", "revision"])
def test_feature_manifest_rejects_data_integrity_errors(mutation):
    manifest = _manifest()
    if mutation == "group_overlap":
        manifest["records"][1]["video_id"] = "video_1"
    elif mutation == "media_overlap":
        manifest["records"][1]["media_sha256"] = "a" * 64
    elif mutation == "count":
        manifest["counts"]["validation"]["videos"] = 2
    else:
        manifest["source_revision"] = "moving-main"
    with pytest.raises(ValueError):
        validate_feature_manifest(manifest)
