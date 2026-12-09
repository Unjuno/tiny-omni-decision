from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.pretrained_reuse.audit_cater_position_input_dependence import (
    _bootstrap_difference,
    _conditional_donor_indices,
    _video_and_axis_mae,
)


def test_conditional_donors_are_distinct_and_preserve_visibility_pattern() -> None:
    visibility = np.asarray(
        [
            [True, False, True],
            [True, False, True],
            [True, False, True],
            [False, True, False],
            [False, True, False],
            [True, True, False],
        ],
        dtype=np.bool_,
    )

    donors, accounting = _conditional_donor_indices(visibility, seed=17)

    assert donors.shape == (6,)
    for recipient, donor in enumerate(donors):
        if donor >= 0:
            assert donor != recipient
            assert np.array_equal(visibility[recipient], visibility[donor])
    assert donors[5] == -1
    assert accounting == {
        "visibility_patterns": 3,
        "eligible_patterns": 2,
        "eligible_examples": 5,
        "excluded_singleton_examples": 1,
    }


def test_conditional_donors_are_deterministic() -> None:
    visibility = np.asarray([[True, False], [True, False], [False, True], [False, True]])

    first, _ = _conditional_donor_indices(visibility, seed=41)
    second, _ = _conditional_donor_indices(visibility, seed=41)

    np.testing.assert_array_equal(first, second)


def test_conditional_donors_reject_non_boolean_visibility() -> None:
    with pytest.raises(ValueError, match="bool array"):
        _conditional_donor_indices(np.asarray([[1, 0]], dtype=np.int64), seed=1)


def test_video_and_axis_mae_masks_absent_slots() -> None:
    prediction = np.zeros((2, 2, 3), dtype=np.float32)
    target = np.ones((2, 2, 3), dtype=np.float32)
    target[0, 1] = 1000.0
    visibility = np.asarray([[True, False], [True, True]], dtype=np.bool_)

    result = _video_and_axis_mae(prediction, target, visibility)

    assert result["videos"] == 2
    assert result["visible_slots"] == 3
    assert result["video_macro_xyz_mae"] == pytest.approx(1.0)
    assert result["coordinate_micro_xyz_mae_by_axis"] == [1.0, 1.0, 1.0]


def test_bootstrap_difference_is_seeded_and_reports_video_unit() -> None:
    donor = np.asarray([2.0, 3.0, 4.0])
    matched = np.asarray([1.0, 1.0, 1.0])

    first = _bootstrap_difference(donor, matched, seed=17, replicates=100)
    second = _bootstrap_difference(donor, matched, seed=17, replicates=100)

    assert first == second
    assert first["unit"] == "video"
    assert first["donor_minus_matched_video_macro_xyz_mae"] == pytest.approx(2.0)


def test_published_manifest_limits_claim_to_train_fit_diagnostic() -> None:
    root = Path(__file__).parents[1]
    path = root / "manifests/pretrained_reuse/cater-position-input-dependence-20261209.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))

    assert manifest["status"] == "COMPLETED_TRAIN_ONLY_INPUT_DEPENDENCE_DIAGNOSTIC"
    assert manifest["scope"]["training_performed"] is False
    assert manifest["scope"]["official_validation_arrays_loaded"] is False
    assert manifest["scope"]["sealed_audit_loaded"] is False
    assert manifest["method"]["interpretation"].startswith("TRAIN-only")
    assert (
        manifest["results"]["matched_video_macro_xyz_mae"]
        < manifest["results"]["same_visibility_donor_video_macro_xyz_mae"]
    )
