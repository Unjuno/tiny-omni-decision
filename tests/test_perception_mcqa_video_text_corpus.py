import pytest

from scripts.build_perception_mcqa_video_text_corpus import records_for_split


def _video(video_id, split, question_ids=(1, 2)):
    return {
        "metadata": {"video_id": video_id, "split": split, "frame_rate": 30, "num_frames": 100},
        "mc_question": [
            {
                "id": question_id,
                "question": f"Question {question_id}?",
                "options": ["one", "two", "three"],
                "answer_id": question_id % 3,
                "reasoning": "descriptive",
                "area": "physics",
                "tag": ["temporal"],
            }
            for question_id in question_ids
        ],
    }


def test_records_keep_all_questions_and_video_group_identity():
    records = records_for_split({"video_1": _video("video_1", "train")}, ["video_1"], "train")
    assert len(records) == 2
    assert {record["video_id"] for record in records} == {"video_1"}
    assert [record["target"] for record in records] == [1, 2]


def test_records_reject_metadata_identity_mismatch():
    with pytest.raises(ValueError, match="metadata"):
        records_for_split({"video_1": _video("video_2", "train")}, ["video_1"], "train")


def test_records_reject_invalid_option_target():
    entry = _video("video_1", "train", question_ids=(1,))
    entry["mc_question"][0]["answer_id"] = 3
    with pytest.raises(ValueError, match="options/answer"):
        records_for_split({"video_1": entry}, ["video_1"], "train")


def test_records_reject_duplicate_question_ids_within_video():
    entry = _video("video_1", "train", question_ids=(1, 1))
    with pytest.raises(ValueError, match="duplicate question IDs"):
        records_for_split({"video_1": entry}, ["video_1"], "train")
