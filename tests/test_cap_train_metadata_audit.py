from __future__ import annotations

import pytest

from scripts.pretrained_reuse.audit_cap_train_metadata import (
    summarize_cap_train_metadata,
)


def test_cap_train_summary_checks_id_and_parent_splits_without_emitting_ids() -> None:
    split = {
        "train": ["scene-a_1", "scene-a_2", "scene-b_1"],
        "val": ["scene-c_1", "scene-d_1"],
    }
    result = summarize_cap_train_metadata(
        split,
        [("scene-a_1", "walk"), ("scene-a_2", "walk"), ("scene-b_1", "run")],
    )

    assert result["split"]["train_val_exact_id_overlap"] == 0
    assert result["split"]["train_val_uuid_prefix_overlap"] == 0
    assert result["train_label_support"]["observed_classes"] == 2
    assert result["train_label_support"]["unique_labelled_instance_ids"] == 3
    assert "scene-a_1" not in repr(result)
    assert "walk" not in repr(result)


@pytest.mark.parametrize(
    "split",
    [
        {"train": ["same_1"], "val": ["same_1"]},
        {"train": ["same_1"], "val": ["same_2"]},
    ],
)
def test_cap_train_summary_rejects_cross_split_instance_or_parent_overlap(split) -> None:
    with pytest.raises(ValueError, match="overlap"):
        summarize_cap_train_metadata(split, [(split["train"][0], "walk")])


def test_cap_train_summary_rejects_truth_rows_outside_train() -> None:
    split = {"train": ["train_1"], "val": ["val_1"]}
    with pytest.raises(ValueError, match="non-TRAIN"):
        summarize_cap_train_metadata(split, [("val_1", "walk")])
