from __future__ import annotations

import hashlib
import io
import json
import tarfile

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from scripts.pretrained_reuse.audit_robocasa365_query_action_coverage import (  # noqa: E402
    audit_query_coverage,
)


def _tar_bytes(members: dict[str, bytes]) -> bytes:
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w") as archive:
        for name, payload in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    return output.getvalue()


def test_query_action_audit_reconciles_sampled_targets_to_source_frames(tmp_path):
    actions = np.zeros((40, 12), dtype=np.float32)
    actions[:, 5] = np.linspace(0, 1, 40)
    actions[30, 11] = 1.0
    parquet_buffer = io.BytesIO()
    table = pa.table({"action": pa.array(actions.tolist(), type=pa.list_(pa.float32()))})
    pq.write_table(table, parquet_buffer)
    schema = {
        "action": {
            "base_motion": {"start": 0, "end": 4},
            "control_mode": {"start": 4, "end": 5},
            "end_effector_position": {"start": 5, "end": 8},
            "end_effector_rotation": {"start": 8, "end": 11},
            "gripper_close": {"start": 11, "end": 12},
        }
    }
    members = {}
    for episode, layout in ((0, 1), (1, 2)):
        members[f"lerobot/data/chunk-000/episode_{episode:06d}.parquet"] = parquet_buffer.getvalue()
        members[f"lerobot/extras/episode_{episode:06d}/ep_meta.json"] = json.dumps(
            {"layout_id": layout, "style_id": 7}
        ).encode()
    members["lerobot/meta/modality.json"] = json.dumps(schema).encode()
    archive_bytes = _tar_bytes(members)
    archive_path = tmp_path / "source.tar"
    archive_path.write_bytes(archive_bytes)
    archive_hash = hashlib.sha256(archive_bytes).hexdigest()

    feature_path = tmp_path / "features.npz"
    np.savez(
        feature_path,
        train_sample_ids=np.asarray(["Task/1:7/episode_000000/q_10"]),
        train_task_indices=np.asarray([0]),
        train_actions=actions[[30]],
        validation_sample_ids=np.asarray(["Task/2:7/episode_000001/q_10"]),
        validation_task_indices=np.asarray([0]),
        validation_actions=actions[[30]],
    )
    feature_hash = hashlib.sha256(feature_path.read_bytes()).hexdigest()
    metadata_path = tmp_path / "feature-metadata.json"
    metadata_path.write_text(
        json.dumps({
            "status": "PASS_FROZEN_VIDEO_STATE_ACTION_FEATURE_EXTRACTION",
            "feature_file_sha256": feature_hash,
            "horizon_frames": 20,
            "samples_by_task": {"train": {"Task": 1}, "validation": {"Task": 1}},
        }),
        encoding="utf-8",
    )
    receipt_path = tmp_path / "receipt.json"
    receipt_path.write_text(
        json.dumps([{
            "task": "Task", "local_path": str(archive_path),
            "bytes": len(archive_bytes), "sha256": archive_hash,
        }]),
        encoding="utf-8",
    )

    result = audit_query_coverage(feature_path, metadata_path, receipt_path)

    assert result["reconciled_selected_episodes"] == 2
    train = result["splits"]["train"]["Task"]
    assert train["full_action_frames"]["rows"] == 40
    assert train["sampled_query_targets"]["rows"] == 1
    assert train["full_action_frames"]["active_row_fraction"]["end_effector_position_5_7"] == 0.975
    assert train["sampled_query_targets"]["gripper_close_counts"] == {"1.0": 1}
