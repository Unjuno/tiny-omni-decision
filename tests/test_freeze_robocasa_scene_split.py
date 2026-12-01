import io
import json
import tarfile

import pytest

from scripts.pretrained_reuse.freeze_robocasa_scene_split import (
    assign_scene_splits,
    build_manifest,
)


def _add_bytes(archive: tarfile.TarFile, name: str, payload: bytes) -> None:
    member = tarfile.TarInfo(name)
    member.size = len(payload)
    archive.addfile(member, io.BytesIO(payload))


def _make_archive(path, episodes):
    with tarfile.open(path, "w") as archive:
        _add_bytes(
            archive,
            "lerobot/meta/info.json",
            json.dumps({"total_frames": 120, "total_videos": 3, "fps": 20}).encode(),
        )
        for index, (layout_id, style_id) in enumerate(episodes):
            _add_bytes(
                archive,
                f"lerobot/extras/episode_{index:06d}/ep_meta.json",
                json.dumps({"layout_id": layout_id, "style_id": style_id}).encode(),
            )
            _add_bytes(
                archive,
                f"lerobot/data/chunk-000/episode_{index:06d}.parquet",
                b"fixture",
            )


def test_scene_split_is_deterministic_and_nonempty():
    groups = {(layout, layout + 100) for layout in range(10)}

    first = assign_scene_splits(groups, seed=17)
    second = assign_scene_splits(set(reversed(sorted(groups))), seed=17)

    assert first == second
    assert set(first.values()) == {"train", "validation"}
    assert sum(value == "validation" for value in first.values()) == 2


def test_shared_scene_identity_stays_in_one_split_across_tasks(tmp_path):
    first_archive = tmp_path / "first.tar"
    second_archive = tmp_path / "second.tar"
    _make_archive(first_archive, [(1, 10), (2, 20), (3, 30)])
    _make_archive(second_archive, [(1, 10), (4, 40), (5, 50)])

    manifest = build_manifest([("task_a", first_archive), ("task_b", second_archive)], seed=17)

    shared = [
        row for row in manifest["episodes"] if row["layout_id"] == 1 and row["style_id"] == 10
    ]
    assert len(shared) == 2
    assert {row["split"] for row in shared} in ({"train"}, {"validation"})
    assert manifest["scene_groups_shared_across_tasks"] == 1
    assert manifest["train_scene_groups"] + manifest["validation_scene_groups"] == 5


def test_split_rejects_invalid_fraction_and_single_group():
    with pytest.raises(ValueError, match="strictly between"):
        assign_scene_splits({(1, 1), (2, 2)}, seed=17, validation_fraction=1.0)
    with pytest.raises(ValueError, match="at least two"):
        assign_scene_splits({(1, 1)}, seed=17)


def test_manifest_rejects_missing_scene_identity(tmp_path):
    archive_path = tmp_path / "bad.tar"
    with tarfile.open(archive_path, "w") as archive:
        _add_bytes(archive, "lerobot/meta/info.json", b"{}")
        _add_bytes(
            archive,
            "lerobot/extras/episode_000000/ep_meta.json",
            b'{"layout_id": 1}',
        )
        _add_bytes(
            archive,
            "lerobot/data/chunk-000/episode_000000.parquet",
            b"fixture",
        )

    with pytest.raises(ValueError, match="layout/style identity"):
        build_manifest([("task", archive_path)])
