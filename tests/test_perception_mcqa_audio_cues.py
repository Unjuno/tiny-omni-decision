import json
import zipfile

import pytest

from scripts.audit_perception_mcqa_audio_cues import analyze_train_archive


def _write_archive(path, *, split="train"):
    records = {
        "video_1": {
            "metadata": {"split": split},
            "mc_question": [
                {
                    "id": 0,
                    "question": "Which statement mentions the music book?",
                    "options": ["a", "b", "c"],
                    "answer_id": 0,
                    "reasoning": "descriptive",
                    "tag": ["language"],
                },
                {
                    "id": 1,
                    "question": "How many times does the person clap?",
                    "options": ["once", "twice", "three times"],
                    "answer_id": 1,
                    "reasoning": "descriptive",
                    "tag": ["action recognition"],
                },
                {
                    "id": 2,
                    "question": "What sound is heard?",
                    "options": ["a bell", "a dog", "rain"],
                    "answer_id": 0,
                    "reasoning": "descriptive",
                    "tag": ["sound"],
                },
            ],
        }
    }
    with zipfile.ZipFile(path, "w") as zipped:
        zipped.writestr("mc_question_train.json", json.dumps(records))


def test_audio_cue_screen_is_train_only_and_retains_context(tmp_path):
    archive = tmp_path / "train.zip"
    _write_archive(archive)

    result = analyze_train_archive(archive, source_revision="test-revision")

    assert result["source"]["question_count"] == 3
    assert result["lexical_screen"]["matched_question_count"] == 3
    assert result["lexical_screen"]["cue_counts_by_question"] == {
        "clap": 1,
        "heard": 1,
        "music": 1,
        "sound": 1,
    }
    assert result["lexical_screen"]["semantic_audio_requirement_verified"] is False


def test_audio_cue_screen_rejects_non_train_or_extra_members(tmp_path):
    archive = tmp_path / "validation.zip"
    _write_archive(archive, split="validation")
    with pytest.raises(ValueError, match="non-train"):
        analyze_train_archive(archive, source_revision="test-revision")

    extra_member = tmp_path / "extra.zip"
    with zipfile.ZipFile(extra_member, "w") as zipped:
        zipped.writestr("mc_question_train.json", "{}")
        zipped.writestr("validation.json", "{}")
    with pytest.raises(ValueError, match="Unexpected annotation archive members"):
        analyze_train_archive(extra_member, source_revision="test-revision")
