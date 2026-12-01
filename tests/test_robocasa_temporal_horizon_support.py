from __future__ import annotations

import json

import pytest

from scripts.pretrained_reuse import audit_robocasa_temporal_horizon_support as audit
from scripts.pretrained_reuse.audit_robocasa_temporal_horizon_support import match_horizon_pairs


def _row(task: str, episode: int, query: int, *, split: str = "train", scene: str = "s1"):
    return {
        "task": task,
        "episode_index": episode,
        "query_frame_index": query,
        "history_frame_indices": [query - 60, query - 40, query - 20, query],
        "split": split,
        "scene_group": scene,
    }


def test_matches_exact_horizon_only_within_same_train_episode_and_scene():
    rows = [
        _row("a", 1, 60),
        _row("a", 1, 80),
        _row("a", 1, 100),
        _row("a", 2, 60, scene="s2"),
        _row("a", 2, 80, scene="s2"),
        _row("a", 3, 60, split="validation", scene="s3"),
        _row("a", 3, 80, split="validation", scene="s3"),
        _row("b", 4, 80, scene="s4"),
    ]

    assert match_horizon_pairs(rows[:5], 20) == [(0, 1), (1, 2), (3, 4)]
    assert match_horizon_pairs(rows[:5], 40) == [(0, 2)]
    with pytest.raises(ValueError, match="crosses"):
        match_horizon_pairs(rows, 20)


def test_rejects_duplicate_identity_and_unregistered_horizon():
    duplicate = [_row("a", 1, 60), _row("a", 1, 60)]
    with pytest.raises(ValueError, match="duplicate"):
        match_horizon_pairs(duplicate, 20)
    with pytest.raises(ValueError, match="predeclared"):
        match_horizon_pairs([_row("a", 1, 60)], 30)


def test_refuses_future_pair_that_crosses_scene_identity():
    rows = [_row("a", 1, 60, scene="s1"), _row("a", 1, 80, scene="s2")]
    with pytest.raises(ValueError, match="crosses"):
        match_horizon_pairs(rows, 20)


def test_train_record_reader_does_not_parse_validation_payload(tmp_path, monkeypatch):
    path = tmp_path / "records.jsonl"
    train = _row("a", 1, 60)
    validation = _row("a", 2, 60, split="validation")
    path.write_text(
        "\n".join((json.dumps(train), json.dumps(validation))) + "\n",
        encoding="utf-8",
    )
    original_loads = audit.json.loads
    parsed = []

    def track_loads(value):
        parsed.append(value)
        return original_loads(value)

    monkeypatch.setattr(audit.json, "loads", track_loads)
    rows, indices = audit.train_rows_and_indices(path)

    assert [row["split"] for row in rows] == ["train"]
    assert indices == [0]
    assert len(parsed) == 1
