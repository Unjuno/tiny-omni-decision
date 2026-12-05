import json
from pathlib import Path

import pytest

from scripts.pretrained_reuse import audit_nlvr_train_quality
from scripts.pretrained_reuse.audit_nlvr_train_quality import audit


def _write_inputs(
    root: Path,
    rows: list[dict[str, object]],
    *,
    truncated: bool = False,
    shared_first_png: tuple[str, str] | None = None,
) -> tuple[Path, Path]:
    train_json = root / "train.json"
    train_json.write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )
    tree = root / "train-tree.json"
    entries = []
    for row in rows:
        identifier = str(row["identifier"])
        directory = str(row["directory"])
        for index in range(6):
            entries.append(
                {
                    "path": f"images/{directory}/train-{identifier}-{index}.png",
                    "type": "blob",
                    "sha": f"oid-{identifier}-{index}",
                    "size": 1,
                }
            )
    if shared_first_png:
        left, right = shared_first_png
        shared_oid = "shared-image-oid"
        for entry in entries:
            if entry["path"].endswith(f"train-{left}-0.png") or entry["path"].endswith(
                f"train-{right}-0.png"
            ):
                entry["sha"] = shared_oid
    tree.write_text(
        json.dumps(
            {
                "sha": audit_nlvr_train_quality.PINNED_TRAIN_TREE_SHA,
                "truncated": truncated,
                "tree": entries,
            }
        ),
        encoding="utf-8",
    )
    return train_json, tree


def _audit_fixture(
    monkeypatch: pytest.MonkeyPatch, train_json: Path, train_tree: Path
) -> dict[str, object]:
    monkeypatch.setattr(
        audit_nlvr_train_quality,
        "PINNED_TRAIN_JSON_SHA256",
        audit_nlvr_train_quality._sha256(train_json),
    )
    return audit(train_json, train_tree, seed=17)


def _row(
    identifier: str, label: str, sentence: str, *, rep: list[object] | None = None
) -> dict[str, object]:
    return {
        "sentence": sentence,
        "label": label,
        "identifier": identifier,
        "directory": "0",
        "evals": {"r0": label},
        "structured_rep": rep or [[{"x_loc": 1, "y_loc": 2, "type": "circle"}], [], []],
    }


def test_audit_keeps_grouped_conflicts_and_is_deterministic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [
        _row("1-0", "true", "A circle is present."),
        _row("1-1", "false", "A circle is present."),
        _row("2-0", "false", "A square is present.", rep=[[{"x_loc": 8}], [], []]),
        _row("3-0", "true", "Three circles are present.", rep=[[], [{"x_loc": 9}], []]),
        _row("4-0", "false", "a circle is present!", rep=[[{"x_loc": 20}], [], []]),
    ]
    train_json, train_tree = _write_inputs(tmp_path, rows)

    first = _audit_fixture(monkeypatch, train_json, train_tree)
    second = _audit_fixture(monkeypatch, train_json, train_tree)

    assert first == second
    assert first["counts"]["rows"] == 5
    assert first["counts"]["conflicting_exact_sentence_and_canonical_scene_keys"] == 1
    assert first["label_conflicts"][0]["sample_ids"] == ["1-0", "1-1"]
    position_metrics = first["position_only_baseline"]["split_metrics"]
    assert sum(item["rows"] for item in position_metrics.values()) == 5
    assert sum(item["correct"] for item in position_metrics.values()) == 2
    assert first["position_only_baseline"]["rule"].startswith("predict true for original")
    components = first["splits"]["sample_component_assignment"]
    assert components["1-0"] == components["1-1"] == components["4-0"]
    assert first["label_conflicts"][0]["opposite_label_pairs"][0]["same_ordered_structured_rep"]
    assert (
        first["splits"]["sample_assignment"]["1-0"] == first["splits"]["sample_assignment"]["1-1"]
    )
    assert (
        first["splits"]["sample_assignment"]["1-0"] == first["splits"]["sample_assignment"]["4-0"]
    )
    assert first["splits"]["cross_split_overlap"] == {
        "parent_id": 0,
        "normalized_sentence": 0,
        "canonical_scene": 0,
        "png_git_oid": 0,
        "sample_id": 0,
    }
    assert first["splits"]["train"]["rows"] + first["splits"]["development"]["rows"] == 5


def test_audit_groups_exact_png_reuse_across_parent_presentations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [
        _row("1-0", "true", "A circle is present."),
        _row("2-0", "false", "A square is present.", rep=[[{"x_loc": 8}], [], []]),
    ]
    train_json, train_tree = _write_inputs(tmp_path, rows, shared_first_png=("1-0", "2-0"))

    result = _audit_fixture(monkeypatch, train_json, train_tree)

    assert (
        result["splits"]["sample_assignment"]["1-0"] == result["splits"]["sample_assignment"]["2-0"]
    )
    assert result["splits"]["cross_split_overlap"]["png_git_oid"] == 0


def test_audit_rejects_incomplete_train_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train_json, train_tree = _write_inputs(
        tmp_path, [_row("1-0", "true", "A shape is present.")], truncated=True
    )
    monkeypatch.setattr(
        audit_nlvr_train_quality,
        "PINNED_TRAIN_JSON_SHA256",
        audit_nlvr_train_quality._sha256(train_json),
    )
    with pytest.raises(ValueError, match="complete"):
        audit(train_json, train_tree)


def test_audit_requires_all_six_image_permutations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train_json, train_tree = _write_inputs(tmp_path, [_row("1-0", "true", "A shape is present.")])
    tree = json.loads(train_tree.read_text(encoding="utf-8"))
    tree["tree"].pop()
    train_tree.write_text(json.dumps(tree), encoding="utf-8")
    monkeypatch.setattr(
        audit_nlvr_train_quality,
        "PINNED_TRAIN_JSON_SHA256",
        audit_nlvr_train_quality._sha256(train_json),
    )

    with pytest.raises(ValueError, match="six train image permutations"):
        audit(train_json, train_tree)
