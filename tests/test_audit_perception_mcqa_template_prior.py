from __future__ import annotations

from scripts.audit_perception_mcqa_template_prior import evaluate, normalize_question


def test_normalization_groups_punctuation_and_case_variants() -> None:
    assert normalize_question("What happens next?") == normalize_question("WHAT happens next!")


def test_leave_video_out_excludes_all_rows_from_same_video() -> None:
    rows = [
        {"video_id": "v1", "template": "same question", "target": 0},
        {"video_id": "v1", "template": "same question", "target": 0},
        {"video_id": "v2", "template": "same question", "target": 2},
    ]
    result = evaluate(rows)
    # With v1 removed, its two rows must not teach the v2 prediction. The
    # correctly smoothed v2 posterior favors class 0, not its own class 2.
    assert result["template_prior"]["accuracy"] == 0.0


def test_query_prior_reports_video_macro_and_shortcut_baseline() -> None:
    rows = [
        {"video_id": "v1", "template": "a", "target": 0},
        {"video_id": "v2", "template": "a", "target": 0},
        {"video_id": "v1", "template": "b", "target": 1},
        {"video_id": "v3", "template": "b", "target": 2},
    ]
    result = evaluate(rows)
    assert result["video_count"] == 3
    assert result["template_count"] == 2
    assert "macro_video_accuracy" in result["template_prior"]
    assert result["global_position_prior"]["accuracy"] >= 0.0


def test_evaluate_rejects_invalid_targets() -> None:
    rows = [{"video_id": "v1", "template": "q", "target": 3}]
    try:
        evaluate(rows)
    except ValueError as exc:
        assert "target" in str(exc)
    else:
        raise AssertionError("invalid answer position should be rejected")
