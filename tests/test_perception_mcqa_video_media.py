import hashlib
import zlib

import pytest

from scripts.acquire_perception_mcqa_video_media import (
    SUPPORTED_ZIP_COMPRESSIONS,
    build_plan,
    fixed_selection,
    smoke_one_member,
)


def _info(member, payload, offset):
    return {
        "member": member,
        "header_offset": offset,
        "compressed_bytes": len(payload),
        "uncompressed_bytes": len(payload),
        "crc32": f"{zlib.crc32(payload) & 0xFFFFFFFF:08x}",
        "compress_type": 8,
        "encrypted": False,
    }


def test_fixed_selection_uses_full_train_and_filters_exposed_validation():
    selected = fixed_selection({"video_1", "video_2"}, {"video_3", "video_4"}, {"video_4"})
    assert selected == {"train": ["video_1", "video_2"], "validation": ["video_3"]}


def test_fixed_selection_rejects_split_overlap_and_unknown_exposure():
    with pytest.raises(ValueError, match="overlap"):
        fixed_selection({"video_1"}, {"video_1"}, set())
    with pytest.raises(ValueError, match="outside"):
        fixed_selection({"video_1"}, {"video_2"}, {"video_3"})


def test_supported_compression_includes_official_bzip2_members():
    assert 12 in SUPPORTED_ZIP_COMPRESSIONS


def test_smoke_rejects_invalid_id_before_creating_output(tmp_path):
    output = tmp_path / "smoke"
    with pytest.raises(ValueError, match="invalid"):
        smoke_one_member(split="train", video_id="../video_1", output_root=output)
    assert not output.exists()


def test_build_plan_reuses_only_crc_verified_media(tmp_path):
    payload = b"verified train clip"
    existing = tmp_path / "video_1.mp4"
    existing.write_bytes(payload)
    wrong = tmp_path / "wrong.mp4"
    wrong.write_bytes(b"different clip")
    expected_existing = _info("videos/video_1.mp4", payload, 10)
    train = {"video_1": {}, "video_2": {}}
    valid = {"video_3": {}, "video_4": {}}
    plan = build_plan(
        train=train,
        valid=valid,
        exposed_valid_ids={"video_4"},
        train_infos={
            "videos/video_1.mp4": expected_existing,
            "videos/video_2.mp4": _info("videos/video_2.mp4", b"new train", 20),
        },
        valid_infos={
            "videos/video_3.mp4": _info("videos/video_3.mp4", b"new valid", 30),
            "videos/video_4.mp4": _info("videos/video_4.mp4", b"exposed", 40),
        },
        local_media={"video_1": [existing], "video_2": [wrong]},
        progress_every=0,
    )

    assert plan["video_ids"]["train"]["count"] == 2
    assert plan["video_ids"]["validation"]["count"] == 1
    assert plan["reuse"]["verified_local_train_videos"] == 1
    assert plan["missing_media"]["train"]["download_members"] == 1
    assert plan["missing_media"]["validation"]["download_members"] == 1
    row = next(item for item in plan["files"] if item["video_id"] == "video_1")
    assert row["reused_sha256"] == hashlib.sha256(payload).hexdigest()
    assert all(item["video_id"] != "video_4" for item in plan["files"])
