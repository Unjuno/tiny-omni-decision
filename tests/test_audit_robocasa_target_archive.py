import tarfile
from pathlib import Path

import pytest

from scripts.pretrained_reuse.audit_robocasa_target_archive import (
    _validate_tar_paths,
    instruction_coverage,
    validate_rosters,
)


def _roster(count, groups):
    return [
        {
            "episode_index": index,
            "layout_id": groups[index % len(groups)][0],
            "style_id": groups[index % len(groups)][1],
        }
        for index in range(count)
    ]


def test_target_roster_requires_expected_episodes_and_disjoint_scenes():
    target = _roster(4, [(20, 1), (21, 1)])
    pretrain = _roster(3, [(1, 1), (2, 1)])
    result = validate_rosters(
        target,
        pretrain,
        expected_scene_count=2,
    )
    assert result["episode_count"] == 4
    assert result["scene_group_count"] == 2
    assert result["scene_overlap_count"] == 0
    assert sorted(result["episodes_per_scene"].values()) == [2, 2]


def test_target_roster_rejects_scene_overlap():
    with pytest.raises(ValueError, match="scene-group overlap"):
        validate_rosters(
            _roster(4, [(1, 1), (20, 1)]),
            _roster(3, [(1, 1), (2, 1)]),
            expected_scene_count=2,
        )


def test_target_roster_rejects_duplicate_episode_ids():
    target = _roster(4, [(20, 1), (21, 1)])
    target[-1]["episode_index"] = target[0]["episode_index"]
    with pytest.raises(ValueError, match="duplicate episode"):
        validate_rosters(
            target,
            _roster(3, [(1, 1), (2, 1)]),
            expected_scene_count=2,
        )


def test_target_roster_records_count_without_dropping_archive_episodes():
    result = validate_rosters(
        _roster(3, [(20, 1), (21, 1)]),
        _roster(3, [(1, 1), (2, 1)]),
        expected_scene_count=2,
    )
    assert result["episode_count"] == 3
    assert result["publisher_count_deviation"] == -497


def test_instruction_overlap_is_exact_and_unicode_normalized_only():
    result = instruction_coverage(
        ["  Place  MILK in cabinet.", "Pick the jar."],
        ["place milk in cabinet.", "Pick another jar."],
    )
    assert result["target_unique_instruction_count"] == 2
    assert result["exact_shared_unique_instruction_count"] == 0
    assert result["normalized_shared_unique_instruction_count"] == 1


def test_tar_path_audit_accepts_regular_members(tmp_path: Path):
    archive_path = tmp_path / "safe.tar"
    with tarfile.open(archive_path, "w") as archive:
        info = tarfile.TarInfo("lerobot/meta/info.json")
        info.size = 2
        import io

        archive.addfile(info, io.BytesIO(b"{}"))
    assert _validate_tar_paths(archive_path) == 1


@pytest.mark.parametrize("unsafe_name", ["../escape", "C:/escape", "lerobot\\escape"])
def test_tar_path_audit_rejects_unsafe_members(tmp_path: Path, unsafe_name: str):
    archive_path = tmp_path / "unsafe.tar"
    with tarfile.open(archive_path, "w") as archive:
        info = tarfile.TarInfo(unsafe_name)
        info.size = 1
        import io

        archive.addfile(info, io.BytesIO(b"x"))
    with pytest.raises(ValueError, match="unsafe tar path"):
        _validate_tar_paths(archive_path)
