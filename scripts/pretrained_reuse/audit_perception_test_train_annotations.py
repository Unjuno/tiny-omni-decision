"""Audit only the pinned Perception Test TRAIN annotation archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from zipfile import ZipFile

SOURCE_REVISION = "3938d2f1ba3a6b502025741cea4cd73c7b3bdfaf"
SOURCE_ARCHIVE_URL = "https://storage.googleapis.com/dm-perception-test/zip_data/train_annotations.zip"
EXPECTED_ARCHIVE_SHA256 = "9eaa6aad3fabdf4cde4955f333cfddf3b9e6839c5abcb271afa410870f640d78"
EXPECTED_ARCHIVE_MD5 = "de6f179b8e591e5c75bb63bec235e79f"
EXPECTED_ARCHIVE_BYTES = 26_247_728
EXPECTED_MEMBER = "all_train.json"
EXPECTED_MEMBER_BYTES = 132_417_530
EXPECTED_TRAIN_VIDEOS = 2_184
TASKS = (
    "object_tracking",
    "action_localisation",
    "sound_localisation",
    "mc_question",
    "point_tracking",
    "grounded_question",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _normalize_text(value: Any) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(value)).casefold().split())


def _segment_integrity(task: str, annotations: list[dict[str, Any]]) -> dict[str, int]:
    checks = Counter()

    def has_decrease(values: list[Any]) -> bool:
        return any(values[index + 1] < values[index] for index in range(len(values) - 1))

    for annotation in annotations:
        if task in {"action_localisation", "sound_localisation"}:
            frame_ids = annotation.get("frame_ids")
            timestamps = annotation.get("timestamps")
            if not isinstance(frame_ids, list) or not isinstance(timestamps, list):
                checks["missing_frame_or_timestamp_lists"] += 1
            elif len(frame_ids) != len(timestamps):
                checks["frame_timestamp_length_mismatch"] += 1
            elif not frame_ids:
                checks["empty_temporal_segment"] += 1
            elif has_decrease(frame_ids):
                checks["nonmonotonic_frame_ids"] += 1
            elif has_decrease(timestamps):
                checks["nonmonotonic_timestamps"] += 1
        elif task == "object_tracking":
            frame_ids = annotation.get("frame_ids")
            timestamps = annotation.get("timestamps")
            boxes = annotation.get("bounding_boxes")
            if not all(isinstance(value, list) for value in (frame_ids, timestamps, boxes)):
                checks["missing_track_lists"] += 1
            elif not (len(frame_ids) == len(timestamps) == len(boxes)):
                checks["track_length_mismatch"] += 1
            elif has_decrease(frame_ids):
                checks["nonmonotonic_track_frame_ids"] += 1
    return dict(checks)


def summarize_train_annotations(videos: dict[str, Any]) -> dict[str, Any]:
    if len(videos) != EXPECTED_TRAIN_VIDEOS:
        raise ValueError(f"expected {EXPECTED_TRAIN_VIDEOS} TRAIN videos, found {len(videos)}")

    split_counts: Counter[str] = Counter()
    task_video_sets = {task: set() for task in TASKS}
    task_annotation_counts: Counter[str] = Counter()
    temporal_integrity: Counter[str] = Counter()
    action_label_counts: Counter[str] = Counter()
    sound_label_counts: Counter[str] = Counter()
    qa_question_count = Counter()
    qa_option_counts: Counter[int] = Counter()
    qa_target_positions: Counter[int] = Counter()
    qa_tags: Counter[str] = Counter()
    qa_text_targets: dict[str, Counter[int]] = defaultdict(Counter)
    qa_option_duplicate_rows = 0
    qa_invalid_target_rows = 0
    qa_empty_question_rows = 0
    qa_empty_reasoning_rows = 0
    group_key_fields = {"script_id", "participant_id"}
    present_group_key_records = 0

    for video_key, record in videos.items():
        if not isinstance(record, dict):
            raise ValueError("video annotation entry is not an object")
        metadata = record.get("metadata")
        if not isinstance(metadata, dict):
            raise ValueError("video metadata is missing or malformed")
        split = str(metadata.get("split", ""))
        split_counts[split] += 1
        if split != "train":
            raise ValueError("train annotation archive contains a non-TRAIN video")
        if video_key != metadata.get("video_id"):
            raise ValueError("top-level video key and metadata video_id differ")
        present_group_key_records += int(group_key_fields.issubset(metadata))

        for task in TASKS:
            annotations = record.get(task)
            if annotations is None:
                annotations = []
            if not isinstance(annotations, list):
                raise ValueError(f"{task} annotations are not a list")
            task_annotation_counts[task] += len(annotations)
            if annotations:
                task_video_sets[task].add(video_key)
            temporal_integrity.update(_segment_integrity(task, annotations))

        for item in record.get("action_localisation", []):
            label_id = item.get("label_id")
            if label_id is not None:
                action_label_counts[str(label_id)] += 1
        for item in record.get("sound_localisation", []):
            label_id = item.get("label_id")
            if label_id is not None:
                sound_label_counts[str(label_id)] += 1

        for question in record.get("mc_question", []):
            options = question.get("options")
            answer_id = question.get("answer_id")
            prompt = question.get("question")
            qa_question_count["rows"] += 1
            if not isinstance(prompt, str) or not _normalize_text(prompt):
                qa_empty_question_rows += 1
            if not isinstance(question.get("reasoning"), str) or not question["reasoning"].strip():
                qa_empty_reasoning_rows += 1
            if not isinstance(options, list):
                qa_invalid_target_rows += 1
                continue
            qa_option_counts[len(options)] += 1
            if not isinstance(answer_id, int) or not 0 <= answer_id < len(options):
                qa_invalid_target_rows += 1
            else:
                qa_target_positions[answer_id] += 1
                if isinstance(prompt, str) and _normalize_text(prompt):
                    prompt_hash = _sha256_bytes(_normalize_text(prompt).encode())
                    qa_text_targets[prompt_hash][answer_id] += 1
            normalized_options = [_normalize_text(option) for option in options]
            if len(set(normalized_options)) != len(normalized_options):
                qa_option_duplicate_rows += 1
            for tag in question.get("tag", []):
                qa_tags[str(tag)] += 1

    task_names = tuple(task_video_sets)
    intersections = {}
    for left_index, left in enumerate(task_names):
        for right in task_names[left_index + 1 :]:
            intersections[f"{left}&{right}"] = len(task_video_sets[left] & task_video_sets[right])
    all_task_video_intersection = set.intersection(*(task_video_sets[task] for task in TASKS))
    qa_majority_correct = sum(max(counts.values()) for counts in qa_text_targets.values())
    qa_total = qa_question_count["rows"]
    qa_valid_total = sum(qa_target_positions.values())

    return {
        "video_records": len(videos),
        "split_counts": dict(sorted(split_counts.items())),
        "official_group_keys_present_in_video_metadata": present_group_key_records,
        "official_group_key_fields": sorted(group_key_fields),
        "task_video_counts": {
            task: len(task_video_sets[task]) for task in TASKS
        },
        "task_annotation_counts": dict(sorted(task_annotation_counts.items())),
        "task_video_intersections": intersections,
        "videos_with_all_six_annotation_types": len(all_task_video_intersection),
        "qa": {
            "question_rows": qa_total,
            "normalized_exact_question_text_count": len(qa_text_targets),
            "valid_target_question_rows": qa_valid_total,
            "question_text_only_majority_accuracy": qa_majority_correct / qa_valid_total,
            "global_answer_position_majority_accuracy": (
                max(qa_target_positions.values()) / qa_valid_total
            ),
            "option_count_distribution": dict(sorted(qa_option_counts.items())),
            "answer_position_distribution": dict(sorted(qa_target_positions.items())),
            "answer_target_invalid_rows": qa_invalid_target_rows,
            "duplicate_option_rows": qa_option_duplicate_rows,
            "empty_question_rows": qa_empty_question_rows,
            "empty_reasoning_rows": qa_empty_reasoning_rows,
            "tag_counts": dict(sorted(qa_tags.items())),
        },
        "action_label_support": dict(sorted(action_label_counts.items())),
        "sound_label_support": dict(sorted(sound_label_counts.items())),
        "temporal_annotation_integrity_warnings": dict(sorted(temporal_integrity.items())),
    }


def audit_archive(archive_path: Path) -> dict[str, Any]:
    archive_bytes = archive_path.read_bytes()
    sha256 = hashlib.sha256(archive_bytes).hexdigest()
    md5 = hashlib.md5(archive_bytes).hexdigest()
    if len(archive_bytes) != EXPECTED_ARCHIVE_BYTES:
        raise ValueError("TRAIN annotation archive byte count does not match pinned HEAD")
    if sha256 != EXPECTED_ARCHIVE_SHA256 or md5 != EXPECTED_ARCHIVE_MD5:
        raise ValueError("TRAIN annotation archive hash does not match pinned source")

    with ZipFile(archive_path) as archive:
        if archive.namelist() != [EXPECTED_MEMBER]:
            raise ValueError("archive members differ from the pinned TRAIN-only schema")
        info = archive.getinfo(EXPECTED_MEMBER)
        if info.file_size != EXPECTED_MEMBER_BYTES:
            raise ValueError("uncompressed TRAIN annotation member size mismatch")
        with archive.open(info) as handle:
            videos = json.load(handle)
    if not isinstance(videos, dict):
        raise ValueError("TRAIN annotation JSON root must be an object")

    return {
        "schema_version": 1,
        "status": "PASS_PINNED_TRAIN_ANNOTATION_STRUCTURE_AUDIT",
        "source": {
            "repository": "google-deepmind/perception_test",
            "revision": SOURCE_REVISION,
            "archive_url": SOURCE_ARCHIVE_URL,
            "archive_sha256": sha256,
            "archive_md5_etag": md5,
            "archive_bytes": len(archive_bytes),
            "member": EXPECTED_MEMBER,
            "member_bytes": info.file_size,
            "member_crc32": f"{info.CRC:08x}",
        },
        "data": summarize_train_annotations(videos),
        "access": {
            "train_annotations_only": True,
            "validation_or_test_annotations_accessed": False,
            "video_or_audio_media_accessed": False,
            "model_or_gpu_used": False,
            "paid_compute": False,
        },
        "limitations": [
            "Publisher split keys script_id/participant_id are absent from downloaded metadata.",
            "TRAIN-only audit; no public validation quality or held-out challenge test result.",
            "Task annotation counts are correlated within videos, not independent samples.",
            "Question-template statistics do not prove audio/video input is necessary.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-annotation-zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists; refusing to overwrite an audit receipt")
    result = audit_archive(args.train_annotation_zip)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "data": result["data"]}, indent=2))


if __name__ == "__main__":
    main()
