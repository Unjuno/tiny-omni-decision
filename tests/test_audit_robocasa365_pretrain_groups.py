import json

import pytest

from scripts.pretrained_reuse.audit_robocasa365_pretrain_groups import (
    group_split,
    parse_group_metadata,
    select_tasks,
)


def _inventory(partition: str, names: list[str]) -> list[dict[str, str]]:
    return [
        {"type": "directory", "path": f"pretrain/{partition}/{name}", "oid": f"oid-{name}"}
        for name in names
    ]


def test_select_tasks_uses_fixed_seed_order_and_excludes_prior_tasks():
    inventories = {
        "composite": _inventory("composite", ["UsedTask", "A", "B", "C"]),
        "atomic": _inventory("atomic", ["D", "E"]),
    }
    first = select_tasks(inventories, seed=17, count=3, excluded=frozenset({"UsedTask"}))
    second = select_tasks(inventories, seed=17, count=3, excluded=frozenset({"UsedTask"}))
    assert first == second
    assert len(first) == 3
    assert all(row["task"] != "UsedTask" for row in first)


def test_select_tasks_offset_continues_same_frozen_hash_order():
    inventories = {
        "composite": _inventory("composite", ["A", "B", "C", "D"]),
        "atomic": _inventory("atomic", ["E", "F", "G"]),
    }
    first = select_tasks(inventories, seed=17, count=3, excluded=frozenset())
    next_batch = select_tasks(
        inventories, seed=17, count=2, offset=3, excluded=frozenset()
    )
    all_ranked = select_tasks(
        inventories, seed=17, count=5, excluded=frozenset()
    )
    assert first + next_batch == all_ranked


@pytest.mark.parametrize(
    "path",
    [
        "target/composite/A/ep_meta.json",
        "pretrain/composite/A/not-ep-meta.json",
    ],
)
def test_group_metadata_rejects_non_pretrain_or_wrong_file(path: str):
    with pytest.raises(ValueError):
        parse_group_metadata(b'{"layout_id":1,"style_id":2}', source_path=path)


def test_group_metadata_reads_only_scene_identity_fields():
    raw = json.dumps(
        {"layout_id": 12, "style_id": 34, "object_cfgs": {"sensitive": "ignored"}}
    ).encode()
    parsed = parse_group_metadata(
        raw,
        source_path="pretrain/composite/Task/20250731/lerobot/extras/episode_000000/ep_meta.json",
    )
    assert parsed["group_id"] == "12:34"
    assert parsed["metadata_sha256"]
    assert "object_cfgs" not in parsed


def test_group_split_excludes_prior_and_exposed_groups_deterministically():
    groups = {f"{index}:1" for index in range(20)}
    prior = {"0:1", "1:1"}
    exposed = {"2:1"}
    first = group_split(groups, prior, exposed, seed=17, validation_fraction=0.2)
    second = group_split(groups, prior, exposed, seed=17, validation_fraction=0.2)
    assert first == second
    assert first["fresh_unique_groups"] == 17
    assert len(first["validation_groups"]) == 4
    assert not set(first["train_groups"]) & set(prior | exposed)
    assert not set(first["validation_groups"]) & set(prior | exposed)


def test_select_tasks_fails_closed_on_target_tree_entries():
    inventories = {
        "composite": [{"type": "directory", "path": "target/composite/A", "oid": "x"}],
        "atomic": [],
    }
    with pytest.raises(ValueError, match="outside the expected PRETRAIN"):
        select_tasks(inventories, count=1, excluded=frozenset())
