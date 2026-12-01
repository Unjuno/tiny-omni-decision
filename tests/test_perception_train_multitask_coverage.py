import json
import zipfile

import pytest

from scripts.analyze_perception_train_multitask_coverage import analyze, normalize_question


def _write_annotations(path, *, split="train"):
    videos = {}
    for index in range(10):
        template = index // 2
        videos[f"video_{index}"] = {
            "metadata": {"split": split},
            "mc_question": [
                {
                    "question": f"Which object is moving {template}?",
                    "options": ["a", "b", "c"],
                    "answer_id": index % 3,
                    "area": "physics",
                },
                {
                    "question": f"Which object is moving {(template + 1) % 5}?",
                    "options": ["a", "b", "c"],
                    "answer_id": (index + 1) % 3,
                    "area": "physics",
                },
            ],
            "action_localisation": [{"label_id": 1}],
            "sound_localisation": [{"label_id": 2}],
            "grounded_question": [],
            "object_tracking": [{"id": 1}],
            "point_tracking": [],
        }
    with zipfile.ZipFile(path, "w") as zipped:
        zipped.writestr("all_train.json", json.dumps(videos))


def test_train_multitask_coverage_and_split_invariants(tmp_path):
    archive = tmp_path / "train_annotations.zip"
    _write_annotations(archive)

    result = analyze(archive, source_revision="test-revision")

    assert normalize_question("Which object is moving 1?") == "which object is moving 1"
    assert result["source"]["annotation_video_count"] == 10
    assert "participant_id" not in result["source"]["annotation_metadata_fields"]
    assert "session_id" not in result["source"]["annotation_metadata_fields"]
    assert result["task_coverage"]["co_located_video_counts"]["mc_action_sound"] == 10
    concentration = result["template_concentration"]
    assert concentration["normalized_question_template_count"] == 5
    assert concentration["templates_repeated_across_videos"] == 5
    assert concentration["video_cooccurrence_component_count"] == 1
    assert concentration["video_cooccurrence_component_sizes_descending"] == [5]
    for fold in concentration["template_folds"]:
        assert fold["video_overlap"] == 0
        assert fold["template_overlap"] == 0
        assert fold["train_video_count"] > 0
        assert fold["validation_video_count"] > 0


def test_analysis_rejects_non_train_annotations(tmp_path):
    archive = tmp_path / "validation_annotations.zip"
    _write_annotations(archive, split="validation")

    with pytest.raises(ValueError, match="explicitly marked train"):
        analyze(archive, source_revision="test-revision")
