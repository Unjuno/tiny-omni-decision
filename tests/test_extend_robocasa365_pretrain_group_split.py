from __future__ import annotations

import pytest

from scripts.pretrained_reuse.extend_robocasa365_pretrain_group_split import (
    extend_group_split,
)


def test_extension_preserves_existing_assignments_and_group_disjointness() -> None:
    old_train = {f"train-{index}" for index in range(8)}
    old_validation = {"validation-0", "validation-1"}
    candidates = old_train | old_validation | {f"new-{index}" for index in range(5)}

    result = extend_group_split(
        existing_train=old_train,
        existing_validation=old_validation,
        candidate_groups=candidates,
        excluded_groups={"prior", "reserved"},
        validation_fraction=0.2,
        seed=17,
    )

    train = set(result["train_groups"])
    validation = set(result["validation_groups"])
    assert old_train <= train
    assert old_validation <= validation
    assert not train & validation
    assert train | validation == candidates
    assert len(validation) == 3
    assert result["new_validation_group_count"] == 1


def test_extension_excludes_prior_and_reserved_groups() -> None:
    result = extend_group_split(
        existing_train={"train"},
        existing_validation={"validation"},
        candidate_groups={"train", "validation", "prior", "reserved", "new"},
        excluded_groups={"prior", "reserved"},
        validation_fraction=0.5,
    )

    assert set(result["train_groups"]) | set(result["validation_groups"]) == {
        "train",
        "validation",
        "new",
    }


def test_extension_is_deterministic_for_new_groups() -> None:
    kwargs = {
        "existing_train": {"old-train"},
        "existing_validation": {"old-validation"},
        "candidate_groups": {"old-train", "old-validation", *(f"new-{i}" for i in range(20))},
        "excluded_groups": set(),
        "validation_fraction": 0.2,
        "seed": 17,
    }

    first = extend_group_split(**kwargs)
    second = extend_group_split(**kwargs)

    assert first == second


def test_extension_rejects_conflicting_or_missing_existing_groups() -> None:
    with pytest.raises(ValueError, match="overlap"):
        extend_group_split(
            existing_train={"same"},
            existing_validation={"same"},
            candidate_groups={"same"},
            excluded_groups=set(),
        )
    with pytest.raises(ValueError, match="missing"):
        extend_group_split(
            existing_train={"missing"},
            existing_validation=set(),
            candidate_groups={"new"},
            excluded_groups=set(),
        )
