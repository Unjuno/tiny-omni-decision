from __future__ import annotations

import pytest

from scripts.audit_vizwiz_split_sensitivity import audit_split_sensitivity
from scripts.audit_vizwiz_train_annotations import _assign_source_groups
from tests.test_audit_vizwiz_train_annotations import _fixture_rows


def test_split_sensitivity_is_deterministic_and_group_disjoint() -> None:
    rows = _fixture_rows()
    first = audit_split_sensitivity(rows)

    assert audit_split_sensitivity(rows) == first
    assert first["media_identity_checked"] is False
    assert first["publisher_validation_or_test_annotations_loaded"] is False
    assert [item["validation_row_target"] for item in first["scenarios"]] == [
        0.15,
        0.20,
        0.25,
        0.30,
    ]
    for scenario in first["scenarios"]:
        splits = scenario["splits"]
        assert splits["train"]["rows"] + splits["validation"]["rows"] == len(rows)
        assert scenario["normalized_question_overlap"] == 0
        assert scenario["image_reference_overlap"] == 0
        for summary in splits.values():
            assert summary["row_weighted_group_concentration_n_eff"] <= summary[
                "question_groups"
            ]


def test_split_sensitivity_rejects_invalid_fraction_configuration() -> None:
    for fractions in (
        {"train": 0.6, "validation": 0.3},
        {"train": float("nan"), "validation": 1.0},
        {},
    ):
        with pytest.raises(ValueError, match="fractions"):
            _assign_source_groups(_fixture_rows(), split_fractions=fractions)
