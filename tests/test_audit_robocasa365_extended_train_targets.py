import pytest

from scripts.pretrained_reuse.audit_robocasa365_extended_train_targets import (
    validate_source_file_manifest,
)


def _row():
    return {
        "episode_index": 12,
        "source_path": (
            "pretrain/composite/TaskA/20250819/lerobot/extras/"
            "episode_000012/ep_meta.json"
        ),
    }


def test_source_manifest_must_exactly_cover_train_parquets():
    row = _row()
    source_path = (
        "pretrain/composite/TaskA/20250819/lerobot/data/chunk-000/episode_000012.parquet"
    )
    manifest = {
        "source_revision": "522e4ffa3bb9d9729f79b241c65fc9e589f2659c",
        "files": {source_path: {"bytes": 123, "sha256": "a" * 64}},
    }

    assert validate_source_file_manifest(manifest, [row]) == manifest["files"]

    manifest["files"]["extra.parquet"] = {"bytes": 123, "sha256": "b" * 64}
    with pytest.raises(ValueError, match="exactly cover"):
        validate_source_file_manifest(manifest, [row])


@pytest.mark.parametrize(
    ("revision", "record", "error"),
    [
        ("wrong", {"bytes": 123, "sha256": "a" * 64}, "revision mismatch"),
        (
            "522e4ffa3bb9d9729f79b241c65fc9e589f2659c",
            {"bytes": 2_000_001, "sha256": "a" * 64},
            "invalid pinned file receipt",
        ),
        (
            "522e4ffa3bb9d9729f79b241c65fc9e589f2659c",
            {"bytes": 123, "sha256": "short"},
            "invalid pinned file receipt",
        ),
    ],
)
def test_source_manifest_rejects_unpinned_or_oversized_entries(revision, record, error):
    row = _row()
    source_path = (
        "pretrain/composite/TaskA/20250819/lerobot/data/chunk-000/episode_000012.parquet"
    )
    manifest = {"source_revision": revision, "files": {source_path: record}}

    with pytest.raises(ValueError, match=error):
        validate_source_file_manifest(manifest, [row])
