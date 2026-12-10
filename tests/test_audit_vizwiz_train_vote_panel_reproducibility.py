from __future__ import annotations

import pytest

from scripts.pretrained_reuse.audit_vizwiz_train_vote_panel_reproducibility import (
    _panel_disagreement_count,
    summarize_vote_panels,
)


def test_exact_panel_allocation_counts_are_symmetric() -> None:
    assert _panel_disagreement_count(0) == 0
    assert _panel_disagreement_count(10) == 0
    assert _panel_disagreement_count(3) == 42
    assert _panel_disagreement_count(4) == 132
    assert _panel_disagreement_count(5) == 252
    assert _panel_disagreement_count(6) == 132
    assert _panel_disagreement_count(7) == 42


@pytest.mark.parametrize("votes", [-1, 11, 1.5])
def test_panel_allocation_rejects_invalid_vote_count(votes: int) -> None:
    with pytest.raises(ValueError):
        _panel_disagreement_count(votes)


def _summary(histogram: dict[int, int]) -> dict:
    full_histogram = {str(value): histogram.get(value, 0) for value in range(11)}
    rows = sum(full_histogram.values())
    return {
        "train_jsonl_sha256": "7526cfeec4dd6c35ffec18816a421ea1ecb1fb12a6ca364c5b97834fc6230738",
        "split_manifest_sha256": "86d065c347e0d1db4f6c093f118d90205c41a05806b192e1a7ff5fc6b8a7964f",
        "scope": {
            "train_split_only": True,
            "publisher_validation_or_test_loaded": False,
            "media_pixels_loaded": False,
            "model_predictions_loaded": False,
            "labels_changed_or_rows_removed": False,
        },
        "rows": rows,
        "by_answer_type_and_publisher_label": {
            "synthetic|answerable": {
                "rows": rows,
                "unanswerable_vote_count_histogram": full_histogram,
            }
        },
    }


def test_summary_exactly_aggregates_252_possible_panel_assignments() -> None:
    result = summarize_vote_panels(_summary({4: 1, 5: 1, 6: 1}))

    assert result["method"]["panel_assignments_per_row"] == 252
    assert result["rows"] == 3
    assert result["all_rows"]["disagreeing_panel_assignments"] == 516
    assert result["all_rows"]["all_panel_assignments"] == 756
    assert result["all_rows"]["panel_majority_disagreement_rate"] == pytest.approx(516 / 756)


def test_summary_requires_split_integrity_and_complete_strata() -> None:
    summary = _summary({0: 1})
    summary["scope"]["publisher_validation_or_test_loaded"] = True
    with pytest.raises(ValueError, match="TRAIN-only"):
        summarize_vote_panels(summary)

    summary = _summary({0: 1})
    summary["rows"] = 2
    with pytest.raises(ValueError, match="strata do not sum"):
        summarize_vote_panels(summary)
