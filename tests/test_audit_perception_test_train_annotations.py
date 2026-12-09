import json

import pytest

from scripts.pretrained_reuse.audit_perception_test_train_annotations import (
    EXPECTED_TRAIN_VIDEOS,
    TASKS,
    audit_archive,
    summarize_train_annotations,
)


def _video(video_id, *, split="train", question=None):
    record = {"metadata": {"video_id": video_id, "split": split}}
    for task in TASKS:
        record[task] = []
    if question is not None:
        record["mc_question"] = [question]
    return record


def _videos():
    videos = {f"video-{index}": _video(f"video-{index}") for index in range(EXPECTED_TRAIN_VIDEOS)}
    return videos


def test_summary_checks_split_ids_and_only_counts_valid_qa_targets():
    videos = _videos()
    videos["video-0"]["mc_question"] = [
        {
            "question": "Which is seen?",
            "options": ["a", "b", "c"],
            "answer_id": 1,
            "reasoning": "visual evidence",
            "tag": ["object"],
        },
        {
            "question": "Which is seen?",
            "options": ["a", "b", "c"],
            "answer_id": 9,
            "reasoning": "bad target",
            "tag": [],
        },
    ]
    result = summarize_train_annotations(videos)
    assert result["qa"]["question_rows"] == 2
    assert result["qa"]["valid_target_question_rows"] == 1
    assert result["qa"]["answer_target_invalid_rows"] == 1
    assert result["qa"]["question_text_only_majority_accuracy"] == 1
    assert result["qa"]["global_answer_position_majority_accuracy"] == 1


def test_summary_rejects_non_train_or_mismatched_video_identity():
    videos = _videos()
    videos["video-0"]["metadata"]["split"] = "validation"
    with pytest.raises(ValueError, match="non-TRAIN"):
        summarize_train_annotations(videos)

    videos = _videos()
    videos["video-0"]["metadata"]["video_id"] = "different"
    with pytest.raises(ValueError, match="video key"):
        summarize_train_annotations(videos)


def test_archive_audit_refuses_unpinned_bytes(tmp_path):
    path = tmp_path / "wrong.zip"
    path.write_bytes(b"not the pinned source")
    with pytest.raises(ValueError, match="byte count"):
        audit_archive(path)


def test_summary_does_not_persist_question_or_reasoning_text():
    videos = _videos()
    videos["video-0"]["mc_question"] = [
        {
            "question": "private prompt phrase",
            "options": ["x", "y", "z"],
            "answer_id": 0,
            "reasoning": "private rationale",
            "tag": [],
        }
    ]
    serialized = json.dumps(summarize_train_annotations(videos))
    assert "private prompt phrase" not in serialized
    assert "private rationale" not in serialized
