import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.acquire_perception_mcqa_video_media import sha256_ids
from scripts.audit_perception_mcqa_data_quality import SOURCE_REVISION
from scripts.extract_perception_mcqa_video_features import (
    _load_progress,
    select_feature_records,
    validate_feature_manifest,
)


def _manifest():
    train = {
        "split": "train",
        "video_id": "video_1",
        "media_path": "/media/train/video_1.mp4",
        "media_sha256": "a" * 64,
        "media_bytes": 123,
    }
    validation = {
        "split": "validation",
        "video_id": "video_2",
        "media_path": "/media/validation/video_2.mp4",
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


def _write_progress(output: Path, *, feature_shape=(8, 768), tensor_sha=None, media_sha=None):
    feature_path = output / "features" / "train" / "video_1.npy"
    feature_path.parent.mkdir(parents=True)
    features = np.zeros(feature_shape, dtype=np.float32)
    np.save(feature_path, features, allow_pickle=False)
    receipt = {
        "split": "train",
        "video_id": "video_1",
        "media_sha256": media_sha or "a" * 64,
        "feature_path": str(feature_path),
        "feature_file_sha256": hashlib.sha256(feature_path.read_bytes()).hexdigest(),
        "feature_tensor_sha256": tensor_sha or hashlib.sha256(features.tobytes()).hexdigest(),
    }
    (output / "feature_progress.jsonl").write_text(json.dumps(receipt) + "\n")
    return receipt


def _expected_progress_record():
    return [{"split": "train", "video_id": "video_1", "media_sha256": "a" * 64}]


def test_load_progress_accepts_finite_hash_bound_features(tmp_path):
    _write_progress(tmp_path)

    done = _load_progress(tmp_path, _expected_progress_record())

    assert list(done) == [("train", "video_1")]


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("media", "media hash"),
        ("tensor", "tensor hash"),
        ("shape", "shape/value"),
        ("outside", "outside this run directory"),
    ],
)
def test_load_progress_rejects_invalid_receipts_and_features(tmp_path, mutation, message):
    receipt = _write_progress(
        tmp_path,
        feature_shape=(7, 768) if mutation == "shape" else (8, 768),
        tensor_sha="0" * 64 if mutation == "tensor" else None,
        media_sha="b" * 64 if mutation == "media" else None,
    )
    if mutation == "outside":
        outside_path = tmp_path.parent / "outside.npy"
        np.save(outside_path, np.zeros((8, 768), dtype=np.float32), allow_pickle=False)
        receipt["feature_path"] = str(outside_path)
    (tmp_path / "feature_progress.jsonl").write_text(json.dumps(receipt) + "\n")

    with pytest.raises(ValueError, match=message):
        _load_progress(tmp_path, _expected_progress_record())


def test_load_progress_rejects_duplicate_video_receipts(tmp_path):
    receipt = _write_progress(tmp_path)
    (tmp_path / "feature_progress.jsonl").write_text(
        json.dumps(receipt) + "\n" + json.dumps(receipt) + "\n"
    )

    with pytest.raises(ValueError, match="duplicate or unexpected"):
        _load_progress(tmp_path, _expected_progress_record())
