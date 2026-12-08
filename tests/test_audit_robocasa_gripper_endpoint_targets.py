import numpy as np
import pytest

from scripts.pretrained_reuse.audit_robocasa_gripper_endpoint_targets import summarize_window


def test_same_endpoint_can_hide_two_interior_command_sign_changes():
    values = np.asarray([-1] * 5 + [1] * 5 + [-1] * 11, dtype=np.float64)

    result = summarize_window(values)

    assert result["endpoint_sign_change"] is False
    assert result["adjacent_sign_change_count_including_zero"] == 2
    assert result["any_adjacent_sign_change_including_zero"] is True
    assert result["nonzero_sign_reversal_count_after_zero_removal"] == 2
    assert result["any_nonzero_sign_reversal_after_zero_removal"] is True


def test_zero_is_reported_without_assuming_it_is_a_physical_transition():
    values = np.asarray([-1] * 10 + [0] + [-1] * 10, dtype=np.float64)

    result = summarize_window(values)

    assert result["endpoint_sign_change"] is False
    assert result["adjacent_sign_change_count_including_zero"] == 2
    assert result["any_adjacent_sign_change_including_zero"] is True
    assert result["nonzero_sign_reversal_count_after_zero_removal"] == 0
    assert result["any_nonzero_sign_reversal_after_zero_removal"] is False
    assert result["zero_sample_count"] == 1


def test_endpoint_change_is_distinct_from_zero_crossing_count():
    values = np.asarray([-1] * 10 + [1] * 11, dtype=np.float64)

    result = summarize_window(values)

    assert result["endpoint_sign_change"] is True
    assert result["adjacent_sign_change_count_including_zero"] == 1
    assert result["any_nonzero_sign_reversal_after_zero_removal"] is True


@pytest.mark.parametrize(
    "values",
    [np.zeros(20, dtype=np.float64), np.asarray([0.0] * 20 + [np.nan])],
)
def test_window_rejects_wrong_length_or_nonfinite_values(values):
    with pytest.raises(ValueError):
        summarize_window(values)
