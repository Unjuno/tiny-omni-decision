import pytest

from scripts.pretrained_reuse.analyze_robocasa_gradient_sum_projection import (
    group_projection_ratios,
    summarize_groups,
)


def test_combined_gradient_projection_accounts_for_norm_ratio():
    primary, auxiliary = group_projection_ratios(
        stage_norm=1.0,
        auxiliary_norm=2.0,
        cosine=-0.2,
        auxiliary_weight=1.0,
    )
    assert primary == pytest.approx(0.6)
    assert auxiliary == pytest.approx(0.9)


def test_zero_projection_is_counted_as_non_decreasing_direction():
    rows = [
        {
            "stage_gradient_l2": 1.0,
            "auxiliary_gradient_l2": 1.0,
            "cosine": -1.0,
        }
    ]
    summary = summarize_groups(rows, weight=1.0)
    assert summary["nonpositive_primary_projection_groups"] == 1
    assert summary["nonpositive_auxiliary_projection_groups"] == 1


def test_projection_rejects_zero_or_nonfinite_norms():
    with pytest.raises(ValueError, match="positive"):
        group_projection_ratios(0.0, 1.0, 0.0, 1.0)
    with pytest.raises(ValueError, match="finite"):
        group_projection_ratios(1.0, 1.0, float("nan"), 1.0)
