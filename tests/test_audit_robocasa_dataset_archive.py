"""Tests for the pinned RoboCasa LeRobot archive data audit."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile

import pytest

from scripts.audit_robocasa_dataset_archive import audit_archive, unsafe_member_names


def _add_bytes(archive: tarfile.TarFile, name: str, value: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(value)
    archive.addfile(info, io.BytesIO(value))


def _add_json(archive: tarfile.TarFile, name: str, value: object) -> None:
    _add_bytes(archive, name, json.dumps(value).encode("utf-8"))


def _make_archive(path) -> str:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    parquet_buffer = io.BytesIO()
    table = pa.table(
        {
            "annotation.human.task_description": pa.array([0, 0], type=pa.int64()),
            "annotation.human.task_name": pa.array([1, 1], type=pa.int64()),
            "observation.state": pa.array(
                [[0.0] * 16, [1.0] * 16], type=pa.list_(pa.float64())
            ),
            "action": pa.array([[0.0] * 12, [1.0] * 12], type=pa.list_(pa.float64())),
            "next.reward": pa.array([0.0, 1.0], type=pa.float32()),
            "next.done": pa.array([False, True], type=pa.bool_()),
            "timestamp": pa.array([0.0, 0.05], type=pa.float32()),
            "frame_index": pa.array([0, 1], type=pa.int64()),
        }
    )
    pq.write_table(table, parquet_buffer)

    with tarfile.open(path, "w") as archive:
        _add_json(
            archive,
            "lerobot/meta/info.json",
            {
                "total_episodes": 1,
                "total_frames": 2,
                "video_path": (
                    "videos/chunk-{episode_chunk:03d}/{video_key}/"
                    "episode_{episode_index:06d}.mp4"
                ),
            },
        )
        _add_json(
            archive,
            "lerobot/meta/modality.json",
            {
                "video": {
                    f"observation.images.{camera}": {}
                    for camera in ("left", "right", "wrist")
                }
            },
        )
        _add_bytes(
            archive,
            "lerobot/meta/tasks.jsonl",
            b'{"task_index":0,"task":"Move the block."}\n{"task_index":1,"task":"MoveBlock"}\n',
        )
        _add_bytes(
            archive,
            "lerobot/meta/episodes.jsonl",
            b'{"episode_index":0,"length":2}\n',
        )
        _add_json(
            archive,
            "lerobot/extras/episode_000000/ep_meta.json",
            {"layout_id": 4, "style_id": 7},
        )
        _add_bytes(
            archive,
            "lerobot/data/chunk-000/episode_000000.parquet",
            parquet_buffer.getvalue(),
        )
        for camera in ("left", "right", "wrist"):
            _add_bytes(
                archive,
                f"lerobot/videos/chunk-000/observation.images.{camera}/episode_000000.mp4",
                f"video-{camera}".encode(),
            )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest


def test_unsafe_member_names_rejects_traversal_and_windows_separators() -> None:
    assert unsafe_member_names(["../escape", "safe/file", "C:\\escape"]) == [
        "../escape",
        "C:\\escape",
    ]


def test_archive_audit_counts_per_frame_labels_and_validates_layout(tmp_path) -> None:
    archive_path = tmp_path / "fixture.tar"
    prior_root = tmp_path / "prior"
    prior_root.mkdir()
    digest = _make_archive(archive_path)

    result = audit_archive(archive_path, prior_root, expected_sha256=digest)

    assert result["frame_count"] == 2
    assert result["reward_step_counts"] == {"0.0": 1, "1.0": 1}
    assert result["done_step_counts"] == {"False": 1, "True": 1}
    assert result["video_camera_file_counts"] == {"left": 1, "right": 1, "wrist": 1}
    assert result["episode_metadata_ids_match_manifest"]
    assert result["parquet_episode_ids_match_manifest"]
    assert result["video_episode_ids_match_manifest"]
    assert result["video_camera_layout_matches_manifest"]
    assert result["frame_count_matches_info"]


def test_archive_audit_rejects_sha256_mismatch(tmp_path) -> None:
    archive_path = tmp_path / "fixture.tar"
    prior_root = tmp_path / "prior"
    prior_root.mkdir()
    _make_archive(archive_path)

    with pytest.raises(ValueError, match="SHA-256"):
        audit_archive(archive_path, prior_root, expected_sha256="0" * 64)
