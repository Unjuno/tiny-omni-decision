import pytest

from scripts.pretrained_reuse.reanalyze_robocasa_gradient_history import summarize_history


def test_summarize_history_uses_only_saved_gradient_snapshots():
    rows = [
        {
            "epoch": 1,
            "gradient_conflict": {
                "gradient_cosines": {"a_vs_b": -0.2},
                "gradient_norms": {"a": 2.0, "b": 1.0},
            },
        },
        {"epoch": 2, "gradient_conflict": None},
        {
            "epoch": 3,
            "gradient_conflict": {
                "gradient_cosines": {"a_vs_b": 0.4},
                "gradient_norms": {"a": 4.0, "b": 3.0},
            },
        },
    ]

    result = summarize_history(rows)

    assert result["snapshot_epochs"] == [1, 3]
    assert result["pairwise_cosines"]["a_vs_b"]["mean_cosine"] == pytest.approx(0.1)
    assert result["pairwise_cosines"]["a_vs_b"]["negative_snapshot_count"] == 1
    assert result["shared_gradient_norms"]["a"]["mean_norm"] == pytest.approx(3.0)


def test_summarize_history_rejects_missing_snapshots():
    with pytest.raises(ValueError, match="no saved gradient-conflict"):
        summarize_history([{"epoch": 1, "gradient_conflict": None}])
