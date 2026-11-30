import hashlib
import json

import pytest

from scripts.pretrained_reuse.evaluate_clotho_fixed_epoch_train_cv import (
    load_saved_fold_ids,
    validate_fixed_run,
)


def _rows() -> list[dict[str, str]]:
    return [
        {"example_id": "a", "group_id": "group-a"},
        {"example_id": "b", "group_id": "group-b"},
        {"example_id": "c", "group_id": "group-c"},
        {"example_id": "d", "group_id": "group-d"},
        {"example_id": "e", "group_id": "group-e"},
    ]


def test_loads_saved_fold_assignment_in_train_row_order() -> None:
    rows = _rows()
    payload = [
        {"example_id": row["example_id"], "group_id": row["group_id"], "fold": i}
        for i, row in enumerate(rows)
    ]

    assert load_saved_fold_ids(rows, payload) == [0, 1, 2, 3, 4]


def test_rejects_uploader_group_split_across_folds() -> None:
    rows = _rows()
    rows[1]["group_id"] = "group-a"
    payload = [
        {"example_id": row["example_id"], "group_id": row["group_id"], "fold": i}
        for i, row in enumerate(rows)
    ]

    with pytest.raises(ValueError, match="one uploader group crosses saved folds"):
        load_saved_fold_ids(rows, payload)


def test_rejects_duplicate_or_missing_examples_in_fold_assignment() -> None:
    rows = _rows()
    payload = [
        {"example_id": row["example_id"], "group_id": row["group_id"], "fold": i}
        for i, row in enumerate(rows[:-1])
    ]
    payload.append(dict(payload[0]))

    with pytest.raises(ValueError, match="duplicate example IDs"):
        load_saved_fold_ids(rows, payload)


def test_refuses_fold_assignment_hash_mismatch(tmp_path) -> None:
    assignment_path = tmp_path / "fold-assignment.json"
    assignment_path.write_text("[]", encoding="utf-8")
    (tmp_path / "protocol.json").write_text(
        json.dumps({"epochs": 24, "folds": 5, "device": "cpu", "seed": 17}),
        encoding="utf-8",
    )
    (tmp_path / "result.json").write_text(
        json.dumps(
            {
                "fold_assignment_sha256": "0" * 64,
                "folds": [],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="fold-assignment hash"):
        validate_fixed_run(tmp_path)


def test_fixed_run_requires_exact_five_by_two_checkpoint_receipts(tmp_path) -> None:
    assignment = []
    (tmp_path / "fold-assignment.json").write_text(json.dumps(assignment), encoding="utf-8")
    digest = hashlib.sha256((tmp_path / "fold-assignment.json").read_bytes()).hexdigest()
    (tmp_path / "protocol.json").write_text(
        json.dumps({"epochs": 24, "folds": 5, "device": "cpu", "seed": 17}),
        encoding="utf-8",
    )
    entries = [
        {
            "fold": fold,
            "arm": arm,
            "best_epoch": 1,
            "final_state_sha256": "a" * 64,
        }
        for fold in range(5)
        for arm in ("hard_majority", "soft_vote")
    ]
    (tmp_path / "result.json").write_text(
        json.dumps({"fold_assignment_sha256": digest, "folds": entries}),
        encoding="utf-8",
    )

    protocol, receipts = validate_fixed_run(tmp_path)

    assert protocol["epochs"] == 24
    assert len(receipts) == 10


def test_rejects_missing_checkpoint_receipt(tmp_path) -> None:
    (tmp_path / "fold-assignment.json").write_text("[]", encoding="utf-8")
    digest = hashlib.sha256((tmp_path / "fold-assignment.json").read_bytes()).hexdigest()
    (tmp_path / "protocol.json").write_text(
        json.dumps({"epochs": 24, "folds": 5, "device": "cpu", "seed": 17}),
        encoding="utf-8",
    )
    entries = [
        {
            "fold": fold,
            "arm": arm,
            "best_epoch": 1,
            "final_state_sha256": "a" * 64,
        }
        for fold in range(5)
        for arm in ("hard_majority", "soft_vote")
    ]
    entries.pop()
    (tmp_path / "result.json").write_text(
        json.dumps({"fold_assignment_sha256": digest, "folds": entries}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="exactly one final checkpoint"):
        validate_fixed_run(tmp_path)
