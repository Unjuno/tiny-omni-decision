import json

import pytest

from scripts.pretrained_reuse.freeze_robocasa_pickplace_sample_manifest import (
    freeze_manifest,
)

REVISION = "e1e5355827e76b937255d252d053017e9a225bbd"
POLICY = "seeded-greedy-task-instruction-stratification-by-layout-style-group-v1"


def _write_inputs(tmp_path, *, overlap=False):
    archive_hashes = {"TaskA": "a" * 64, "TaskB": "b" * 64}
    train_group = "1:1"
    validation_group = train_group if overlap else "2:2"
    audit = {
        "source_repository": "robocasa/robocasa",
        "source_revision": REVISION,
        "seed": 17,
        "validation_fraction": 0.5,
        "split_policy": POLICY,
        "split_manifest_sha256": "c" * 64,
        "tasks": {
            "TaskA": {
                "archive_sha256": archive_hashes["TaskA"],
                "episodes": [
                    {
                        "task_name": "TaskA",
                        "episode_index": 0,
                        "scene_group": train_group,
                        "split": "train",
                    }
                ],
            },
            "TaskB": {
                "archive_sha256": archive_hashes["TaskB"],
                "episodes": [
                    {
                        "task_name": "TaskB",
                        "episode_index": 1,
                        "scene_group": validation_group,
                        "split": "validation",
                    }
                ],
            },
        },
    }
    receipt = {
        "source_repository_revision": REVISION,
        "results": [{"task": "TaskA", "sha256": archive_hashes["TaskA"], "bytes": 10}],
    }
    drawer_receipt = {
        "task": "TaskB",
        "sha256": archive_hashes["TaskB"],
        "bytes": 20,
        "source_revision": REVISION,
    }
    audit_path = tmp_path / "audit.json"
    receipt_path = tmp_path / "receipt.json"
    drawer_path = tmp_path / "drawer.json"
    audit_path.write_text(json.dumps(audit), encoding="utf-8")
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    drawer_path.write_text(json.dumps(drawer_receipt), encoding="utf-8")
    return audit_path, receipt_path, drawer_path


def test_freeze_manifest_preserves_source_hashes_and_grouped_split(tmp_path):
    paths = _write_inputs(tmp_path)
    output = tmp_path / "frozen" / "manifest.json"

    result = freeze_manifest(*paths, output)

    manifest = json.loads(output.read_text(encoding="utf-8"))
    assert result["episodes"] == 2
    assert result["train_groups"] == result["validation_groups"] == 1
    assert manifest["source_repository_revision"] == REVISION
    assert [row["task"] for row in manifest["archive_receipts"]] == ["TaskA", "TaskB"]
    assert manifest["episodes"][1]["layout_id"] == 2


def test_freeze_manifest_rejects_scene_group_overlap(tmp_path):
    paths = _write_inputs(tmp_path, overlap=True)

    with pytest.raises(ValueError, match="group overlap"):
        freeze_manifest(*paths, tmp_path / "manifest.json")


def test_freeze_manifest_refuses_to_overwrite(tmp_path):
    paths = _write_inputs(tmp_path)
    output = tmp_path / "manifest.json"
    output.write_text("keep", encoding="utf-8")

    with pytest.raises(FileExistsError):
        freeze_manifest(*paths, output)
    assert output.read_text(encoding="utf-8") == "keep"
