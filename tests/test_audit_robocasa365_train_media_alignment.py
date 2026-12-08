import hashlib
import json
from pathlib import Path

import pytest

from scripts.pretrained_reuse.audit_robocasa365_train_media_alignment import (
    _alignment_pass,
    select_train_examples,
)


def test_select_train_examples_uses_global_train_groups_and_verified_rows(tmp_path: Path):
    inventory = tmp_path / "inventory"
    inventory.mkdir()
    parquet_root = tmp_path / "parquet"
    parquet = parquet_root / "composite" / "TaskA" / "episode_000003.parquet"
    parquet.parent.mkdir(parents=True)
    parquet.write_bytes(b"pinned local parquet")
    group_rows = inventory / "group-rows.jsonl"
    row = {
        "source_path": (
            "pretrain/composite/TaskA/20250717/lerobot/extras/episode_000003/ep_meta.json"
        ),
        "group_id": "12:34",
        "metadata_sha256": "a" * 64,
    }
    group_rows.write_text(json.dumps(row) + "\n", encoding="utf-8")
    manifest = {
        "attempts": [
            {
                "path_outside_repository": str(inventory.resolve()),
                "group_rows_sha256": hashlib.sha256(group_rows.read_bytes()).hexdigest(),
            }
        ]
    }
    combined = {
        "split": {
            "train_groups": ["12:34", *[f"t{i}" for i in range(804)]],
            "validation_groups": [f"v{i}" for i in range(202)],
        },
        "selection": {"tasks": [{"partition": "composite", "task": "TaskA"}]},
    }

    selected = select_train_examples(
        manifest=manifest,
        combined=combined,
        inventory_root=tmp_path,
        parquet_root=parquet_root,
    )

    assert len(selected) == 1
    assert selected[0]["group_id"] == "12:34"
    assert selected[0]["episode_index"] == 3
    assert Path(selected[0]["parquet_path"]) == parquet


def test_select_train_examples_rejects_train_validation_group_overlap(tmp_path: Path):
    with pytest.raises(ValueError, match="combined group split is inconsistent"):
        select_train_examples(
            manifest={},
            combined={
                "split": {"train_groups": ["g"], "validation_groups": ["g"]},
                "selection": {"tasks": []},
            },
            inventory_root=tmp_path,
            parquet_root=tmp_path,
        )


def test_alignment_requires_frame_count_and_timestamps_to_match():
    assert _alignment_pass(
        {"video_frames": 100, "parquet_rows": 100, "timestamps_within_100_microseconds": True}
    )
    assert not _alignment_pass(
        {"video_frames": 99, "parquet_rows": 100, "timestamps_within_100_microseconds": True}
    )
    assert not _alignment_pass(
        {"video_frames": 100, "parquet_rows": 100, "timestamps_within_100_microseconds": False}
    )
