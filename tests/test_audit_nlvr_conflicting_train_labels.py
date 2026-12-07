from __future__ import annotations

import json

import pytest

from scripts.audit_nlvr_conflicting_train_labels import _semantic_truth, verify_pair


def _representation() -> list[list[dict[str, object]]]:
    return [
        [{"y_loc": 80, "size": 20, "type": "square", "x_loc": 40, "color": "Black"}],
        [{"y_loc": 80, "size": 20, "type": "square", "x_loc": 40, "color": "Black"}],
        [{"y_loc": 80, "size": 20, "type": "square", "x_loc": 40, "color": "Yellow"}],
    ]


def test_fixed_sentence_semantics_from_structured_representation() -> None:
    assert _semantic_truth("There is 1 yellow block", _representation()) is True


def test_exact_image_and_representation_conflict_is_reported_without_relabeling(tmp_path) -> None:
    image = b"pinned synthetic image bytes"
    for identifier in ("2274-1", "2274-2"):
        (tmp_path / f"train-{identifier}-0.png").write_bytes(image)
    tree = {
        f"images/19/train-{identifier}-{permutation}.png": {
            "sha": f"same-{permutation}",
            "type": "blob",
        }
        for identifier in ("2274-1", "2274-2")
        for permutation in range(6)
    }
    rows = {
        "2274-1": {
            "identifier": "2274-1",
            "directory": "19",
            "sentence": "There is 1 yellow block",
            "structured_rep": _representation(),
            "label": "true",
            "evals": {"r2": "true"},
        },
        "2274-2": {
            "identifier": "2274-2",
            "directory": "19",
            "sentence": "There is 1 yellow block",
            "structured_rep": _representation(),
            "label": "false",
            "evals": {"r0": "false"},
        },
    }

    result = verify_pair(rows, tree, tmp_path, ("2274-1", "2274-2"))

    assert result["same_normalized_sentence_and_structured_rep"] is True
    assert result["all_six_image_git_blob_sequences_identical"] is True
    assert result["labels"] == ["true", "false"]
    assert result["structured_rep_semantic_truth"] == "true"
    assert result["validator_counts"] == [1, 1]
    assert "relabeled" not in json.dumps(result).lower()


def test_semantic_audit_fails_closed_on_unknown_sentence() -> None:
    with pytest.raises(ValueError, match="unrecognized fixed audit sentence"):
        _semantic_truth("unknown", _representation())
