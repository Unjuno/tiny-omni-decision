import pytest

from scripts.audit_perception_mcqa_data_quality import audit_annotations


def _video(split, answer_id):
    return {
        "metadata": {"split": split, "video_id": f"video_{split}"},
        "mc_question": [
            {
                "id": 1,
                "question": "Where is the object?",
                "options": ["left", "middle", "right"],
                "answer_id": answer_id,
                "reasoning": "descriptive",
                "area": "physics",
                "tag": ["spatial relations"],
            }
        ],
    }


def test_audit_excludes_previously_exposed_validation_and_detects_video_signal():
    train = {"video_train": _video("train", 0)}
    valid = {"video_valid": _video("valid", 2), "video_seen": _video("valid", 1)}
    report = audit_annotations(train, valid, {"video_seen"})

    assert report["prior_exposure"]["validation_video_ids_exposed"] == 1
    assert report["prior_exposure"]["remaining_exact_id_unexposed_validation_video_ids"] == 1
    assert report["splits"]["remaining_validation"]["question_count"] == 1
    assert report["cross_split_overlap"]["shared_exact_question_and_option_sets"] == 1
    assert (
        report["cross_split_overlap"][
            "shared_sets_with_any_cross_split_correct_option_disagreement"
        ]
        == 1
    )


def test_audit_rejects_video_overlap_between_official_splits():
    shared = _video("train", 0)
    with pytest.raises(ValueError, match="overlap"):
        audit_annotations({"same": shared}, {"same": _video("valid", 1)}, set())


def test_audit_rejects_metadata_identity_mismatch():
    row = _video("train", 0)
    row["metadata"]["video_id"] = "different"
    with pytest.raises(ValueError, match="identity"):
        audit_annotations({"video_train": row}, {"video_valid": _video("valid", 1)}, set())


def test_audit_rejects_invalid_option_structure():
    row = _video("train", 0)
    row["mc_question"][0]["options"] = ["only one"]
    with pytest.raises(ValueError, match="invalid MCQA"):
        audit_annotations({"video_train": row}, {"video_valid": _video("valid", 1)}, set())


def test_audit_rejects_missing_question_metadata():
    row = _video("train", 0)
    del row["mc_question"][0]["reasoning"]
    with pytest.raises(ValueError, match="question metadata"):
        audit_annotations({"video_train": row}, {"video_valid": _video("valid", 1)}, set())


def test_audit_reports_duplicate_options_without_rewriting_rows():
    train = {"video_train": _video("train", 0)}
    train["video_train"]["mc_question"][0]["options"] = ["left", "LEFT", "right"]
    report = audit_annotations(train, {"video_valid": _video("valid", 2)}, set())
    assert report["splits"]["train"]["duplicate_option_rows_after_normalization"] == 1
