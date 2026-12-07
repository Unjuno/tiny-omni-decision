from pathlib import Path

import pytest

from scripts.audit_clevrer_exposure_inventory_extended import (
    is_inventory_receipt_dir,
    path_is_excluded,
    train_scene_from_row,
)


@pytest.mark.parametrize(
    "path",
    [
        Path("sample/test/train.jsonl"),
        Path("sample/tests/fixtures/clevrer-questions.json"),
        Path("sample/sealed-data/rows.jsonl"),
        Path("sample/audits/scene-ids.json"),
        Path("sample/fresh-audit/manifest.json"),
        Path("sample/clevrer-holdout-01/train.jsonl"),
        Path("sample/model-evaluation/train.jsonl"),
    ],
)
def test_excludes_protected_split_paths(path: Path) -> None:
    assert path_is_excluded(path)


def test_keeps_validation_path_in_exposure_inventory() -> None:
    assert not path_is_excluded(Path("sample/validation/rows.jsonl"))


def test_excludes_package_test_data_and_virtual_environments() -> None:
    assert path_is_excluded(
        Path("clevrer-run/feature-env/Lib/site-packages/numpy/tests/data/x.csv")
    )


def test_receipt_directory_is_outside_source_scan_by_contract() -> None:
    assert is_inventory_receipt_dir(Path("clevrer-train-exposure-inventory-20261104"))
    assert not is_inventory_receipt_dir(Path("clevrer-train-exposure-data-v2"))


def test_extracts_official_train_scene_group_id() -> None:
    assert train_scene_from_row({"scene_group_id": "clevrer:train:scene:000123"}) == 123


def test_scene_index_requires_train_split_and_known_source() -> None:
    assert train_scene_from_row({"scene_index": 123, "split": "train"}) == 123
    assert train_scene_from_row({"scene_index": 123, "split": "validation"}) is None
    assert train_scene_from_row(
        {"scene_index": 123, "split": "train", "source": "another-dataset"}
    ) is None


def test_rejects_scene_indices_outside_official_train_range() -> None:
    assert train_scene_from_row({"scene_index": 10_000, "split": "train"}) is None
