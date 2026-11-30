import hashlib
import json
import tarfile

import numpy as np
import pytest

from scripts.pretrained_reuse import preflight_robocasa_action_option_codebooks as module


def test_group_folds_are_deterministic_and_keep_groups_together():
    groups = [f"scene-{index}" for index in range(25) for _ in range(index % 3 + 1)]
    first = module.group_fold_map(groups)
    second = module.group_fold_map(groups)
    assert first == second
    assert len(first) == 25
    assert set(first.values()) == set(range(5))


def test_group_folds_reject_too_few_groups():
    with pytest.raises(ValueError, match="independent group"):
        module.group_fold_map(["a", "b", "c", "d"])


def test_kmeans_handles_duplicate_vectors_and_empty_options():
    data = np.zeros((12, 10), dtype=np.float64)
    centers, labels = module.fit_kmeans(data, 4, seed=17)
    assert centers.shape == (4, 10)
    assert labels.shape == (12,)
    assert np.isfinite(centers).all()


def test_transform_uses_only_fit_partition_statistics():
    values = np.zeros((6, 12), dtype=np.float64)
    values[:4, 0] = [0.0, 1.0, 2.0, 3.0]
    values[4:, 0] = 10000.0
    transformed, median, scale = module.fit_transform(values, np.array([0, 1, 2, 3]))
    assert median[0] == 1.5
    assert scale[0] == 1.5
    assert transformed[4, 0] > 6000


def test_collect_train_actions_never_loads_validation_parquet(tmp_path, monkeypatch):
    archive_path = tmp_path / "train.tar"
    archive_path.write_bytes(b"frozen archive placeholder")
    digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    manifest = {
        "source_repository_revision": module.EXPECTED_SOURCE_REVISION,
        "archive_receipts": [{"task": "task", "sha256": digest}],
        "episodes": [
            {"task": "task", "episode_index": 0, "scene_group": "train-scene", "split": "train"},
            {
                "task": "task",
                "episode_index": 1,
                "scene_group": "validation-scene",
                "split": "validation",
            },
        ],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    loaded = []

    class FakeArchive:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(tarfile, "open", lambda *_args, **_kwargs: FakeArchive())

    def fake_rows(_archive, _task, episode_index):
        loaded.append(episode_index)
        frame_count = 101
        return {
            "episode_index": [episode_index] * frame_count,
            "frame_index": list(range(frame_count)),
            "action": np.zeros((frame_count, module.ACTION_DIMS)).tolist(),
        }

    monkeypatch.setattr(module, "_episode_rows", fake_rows)
    rows, provenance = module.collect_train_actions(manifest_path, {"task": archive_path})
    assert loaded == [0]
    assert rows
    assert all(row["episode_index"] == 0 for row in rows)
    assert provenance["archive_sha256"]["task"] == digest


def test_evaluate_codebooks_records_fixed_candidate_counts():
    records = []
    for group in range(10):
        for row in range(8):
            action = np.zeros(module.ACTION_DIMS, dtype=np.float64)
            action[0] = group * 0.1 + row * 0.01
            action[4] = 1 if row % 2 else -1
            action[11] = 1 if group % 2 else -1
            records.append({"task": "task", "scene_group": f"scene-{group}", "action": action})
    result = module.evaluate_codebooks(records)
    assert result["option_counts"] == [4, 8, 16]
    assert result["tasks"]["task"]["4"]["oof_rows"] == len(records)
