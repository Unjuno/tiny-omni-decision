import json
import zipfile

import pytest

from scripts.audit_perception_train_multitask_overlap import (
    _action_sample_coverage,
    _uniform_indices,
    audit_training_alignment,
)
from scripts.extract_frozen_videoprism_features import uniform_indices


def _write_zip(path, member, value):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(member, json.dumps(value, sort_keys=True))


def _example(tmp_path):
    source = {
        "metadata": {"split": "train", "video_id": "video_1"},
        "mc_question": [
            {
                "id": 7,
                "question": "What happens?",
                "options": ["A", "B", "C"],
                "answer_id": 1,
                "reasoning": "Predictive",
                "area": "Physics",
                "tag": ["temporal"],
            }
        ],
        "action_localisation": [{"label_id": 3, "timestamps": [0, 1]}],
        "sound_localisation": [{"label_id": 4, "timestamps": [0, 1]}],
        "object_tracking": [],
        "point_tracking": [],
        "grounded_question": [],
    }
    mcqa = {"video_1": {"mc_question": source["mc_question"]}}
    corpus_row = {
        "sample_id": "video_1:7",
        "video_id": "video_1",
        "source_video_id": "video_1",
        "source_split": "train",
        "question_id": 7,
        "question": "What happens?",
        "options": ["A", "B", "C"],
        "target": 1,
        "reasoning_type": "Predictive",
        "area": "Physics",
        "tags": ["temporal"],
    }
    all_path = tmp_path / "all-train.zip"
    mcqa_path = tmp_path / "mcqa-train.zip"
    corpus_path = tmp_path / "train.jsonl"
    _write_zip(all_path, "all_train.json", {"video_1": source})
    _write_zip(mcqa_path, "mc_question_train.json", mcqa)
    corpus_path.write_text(json.dumps(corpus_row) + "\n", encoding="utf-8")
    return all_path, mcqa_path, corpus_path


def test_audit_counts_aligned_tasks_and_checks_exact_mcqa_content(tmp_path):
    all_path, mcqa_path, corpus_path = _example(tmp_path)

    result = audit_training_alignment(
        all_train_archive=all_path,
        mcqa_train_archive=mcqa_path,
        frozen_corpus_train=corpus_path,
        expected_all_train_sha256=None,
        expected_all_train_json_sha256=None,
        expected_mcqa_sha256=None,
    )

    assert result["status"] == "PASS_PERCEPTION_TRAIN_MULTITASK_ALIGNMENT"
    assert result["matched_mcqa_train_videos"] == 1
    assert result["exact_mcqa_questions_matched_to_frozen_corpus"] == 1
    assert result["aligned_auxiliary_train_tasks"]["action_localisation"] == {
        "videos": 1,
        "annotations": 1,
    }
    assert result["aligned_auxiliary_train_tasks"]["sound_localisation"] == {
        "videos": 1,
        "annotations": 1,
    }


def test_audit_fails_closed_when_mcqa_labels_differ(tmp_path):
    all_path, mcqa_path, corpus_path = _example(tmp_path)
    with zipfile.ZipFile(all_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "all_train.json",
            json.dumps(
                {
                    "video_1": {
                        "metadata": {"split": "train", "video_id": "video_1"},
                        "mc_question": [],
                    }
                }
            ),
        )

    with pytest.raises(ValueError, match="annotation mismatch"):
        audit_training_alignment(
            all_train_archive=all_path,
            mcqa_train_archive=mcqa_path,
            frozen_corpus_train=corpus_path,
            expected_all_train_sha256=None,
            expected_all_train_json_sha256=None,
            expected_mcqa_sha256=None,
        )


def test_audit_rejects_validation_rows_in_train_corpus(tmp_path):
    all_path, mcqa_path, corpus_path = _example(tmp_path)
    row = json.loads(corpus_path.read_text(encoding="utf-8"))
    row["source_split"] = "validation"
    corpus_path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="non-train"):
        audit_training_alignment(
            all_train_archive=all_path,
            mcqa_train_archive=mcqa_path,
            frozen_corpus_train=corpus_path,
            expected_all_train_sha256=None,
            expected_all_train_json_sha256=None,
            expected_mcqa_sha256=None,
        )


def test_action_coverage_uses_the_extractor_sample_indices_and_checks_bounds():
    stats, labels, per_label = _action_sample_coverage(
        {"num_frames": 17, "frame_rate": 30.0},
        [
            {
                "label_id": 3,
                "label": "missed interval",
                "timestamps": [100_000, 133_333],
                "frame_ids": [3, 4],
            },
            {
                "label_id": 4,
                "label": "sampled interval",
                "timestamps": [166_667, 200_000],
                "frame_ids": [5, 6],
            },
            {
                "label_id": 5,
                "label": "out of bounds",
                "timestamps": [33_333, 566_667],
                "frame_ids": [1, 17],
            },
        ],
    )

    assert stats["segments_total"] == 3
    assert stats["segments_valid"] == 2
    assert stats["segments_invalid"] == 1
    assert stats["segments_hit_by_sampled_frame"] == 1
    assert stats["segments_without_sampled_frame"] == 1
    assert stats["videos_with_any_sampled_action_frame"] == 1
    assert stats["timestamp_frame_endpoints"] == 4
    assert stats["timestamp_endpoints_within_half_frame"] == 4
    assert stats["timestamp_frame_endpoint_mismatches"] == 0
    assert labels == {"missed interval": 1, "sampled interval": 1}
    assert per_label["missed interval"] == {"segments": 1}
    assert per_label["sampled interval"] == {"segments": 1, "hit": 1}


@pytest.mark.parametrize("frame_count", [1, 8, 17, 301, 1051])
def test_action_coverage_sampler_matches_path_a(frame_count):
    assert _uniform_indices(frame_count) == uniform_indices(frame_count)
