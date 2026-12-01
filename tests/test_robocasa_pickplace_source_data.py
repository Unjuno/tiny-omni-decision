import io
import tarfile

import pytest

from scripts.pretrained_reuse.audit_robocasa_pickplace_source_data import (
    _safe_members,
    deterministic_scene_split,
    deterministic_stratified_scene_split,
)


def test_scene_split_is_deterministic_and_keeps_all_groups_once():
    groups = [f"layout-{index % 9}:style-{index}" for index in range(31)]

    first = deterministic_scene_split(groups, seed=17, validation_fraction=0.25)
    second = deterministic_scene_split(groups, seed=17, validation_fraction=0.25)

    assert first == second
    assert set(first) == set(groups)
    assert sum(split == "validation" for split in first.values()) == 8
    assert sum(split == "train" for split in first.values()) == 23


def test_scene_split_rejects_duplicate_group_ids():
    with pytest.raises(ValueError, match="unique"):
        deterministic_scene_split(["scene-a", "scene-a"])


@pytest.mark.parametrize("fraction", [0.0, 1.0, -0.2, 1.2])
def test_scene_split_rejects_invalid_validation_fraction(fraction):
    with pytest.raises(ValueError, match="between zero and one"):
        deterministic_scene_split(["scene-a", "scene-b"], validation_fraction=fraction)


def test_stratified_split_is_deterministic_and_keeps_scene_groups_intact():
    group_strata = {
        "scene-a": {"task-a:common", "task-a:rare"},
        "scene-b": {"task-a:common", "task-a:rare"},
        "scene-c": {"task-a:common"},
        "scene-d": {"task-b:common"},
        "scene-e": {"task-b:common"},
        "scene-f": {"task-b:common"},
    }

    first = deterministic_stratified_scene_split(group_strata, seed=17, validation_fraction=0.5)
    second = deterministic_stratified_scene_split(group_strata, seed=17, validation_fraction=0.5)

    assert first == second
    assert set(first) == set(group_strata)
    assert sum(split == "validation" for split in first.values()) == 3
    rare_splits = {first[group] for group in ("scene-a", "scene-b")}
    assert rare_splits == {"train", "validation"}


def test_stratified_split_rejects_empty_group_metadata():
    with pytest.raises(ValueError, match="non-empty strata"):
        deterministic_stratified_scene_split({"scene-a": set(), "scene-b": {"task"}})


def test_safe_member_index_rejects_parent_traversal():
    archive_bytes = io.BytesIO()
    with tarfile.open(fileobj=archive_bytes, mode="w") as archive:
        member = tarfile.TarInfo("lerobot/../outside.txt")
        member.size = 1
        archive.addfile(member, io.BytesIO(b"x"))
    archive_bytes.seek(0)

    with tarfile.open(fileobj=archive_bytes, mode="r") as archive:
        with pytest.raises(ValueError, match="unsafe"):
            _safe_members(archive)


def test_safe_member_index_rejects_symbolic_links():
    archive_bytes = io.BytesIO()
    with tarfile.open(fileobj=archive_bytes, mode="w") as archive:
        member = tarfile.TarInfo("lerobot/link")
        member.type = tarfile.SYMTYPE
        member.linkname = "../outside"
        archive.addfile(member)
    archive_bytes.seek(0)

    with tarfile.open(fileobj=archive_bytes, mode="r") as archive:
        with pytest.raises(ValueError, match="non-regular"):
            _safe_members(archive)
