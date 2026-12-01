"""Audit HoloAssist train/validation annotations without opening test labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

SPLIT_FILES = {
    "train": "train-v1_2.txt",
    "validation": "val-v1_2.txt",
    "test": "test-v1_2.txt",
}

ACTION_CORRECTNESS = {
    "correct action",
    "wrong action, corrected by instructor verbally",
    "wrong action, corrected by student",
    "wrong action, not corrected",
    "otherwise",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_split_ids(path: Path) -> dict[str, set[str]]:
    with zipfile.ZipFile(path) as archive:
        rows = {
            split: [
                row.strip()
                for row in archive.read(filename).decode("utf-8").splitlines()
                if row.strip()
            ]
            for split, filename in SPLIT_FILES.items()
        }
    if any(not ids for ids in rows.values()):
        raise ValueError("one or more official split lists are empty")
    if any(len(values) != len(set(values)) for values in rows.values()):
        raise ValueError("duplicate IDs found in an official split list")
    result = {split: set(values) for split, values in rows.items()}
    if result["train"] & result["validation"]:
        raise ValueError("train/validation session overlap")
    if result["train"] & result["test"] or result["validation"] & result["test"]:
        raise ValueError("official split session overlap")
    return result


def _bucket(value: Any, allowed: set[str]) -> str:
    if not isinstance(value, str):
        return "_missing_or_non_string"
    normalized = " ".join(value.strip().lower().split())
    return normalized if normalized in allowed else "_other_or_unrecognized"


def summarize_trainval(split_path: Path, annotation_path: Path) -> dict[str, Any]:
    split_ids = load_split_ids(split_path)
    # The source file is explicitly trainval; it does not contain the official test annotations.
    payload = json.loads(annotation_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("expected a top-level annotation list")

    ids = [str(row.get("video_name", "")) for row in payload]
    if any(not item for item in ids):
        raise ValueError("annotation record is missing video_name")
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate annotation video_name")
    test_matches = set(ids) & split_ids["test"]
    if test_matches:
        raise ValueError("trainval annotations unexpectedly contain official test IDs")

    split_for_id = {
        session_id: split
        for split, session_ids in split_ids.items()
        for session_id in session_ids
    }
    selected = [
        row
        for row in payload
        if row["video_name"] in split_for_id
        and split_for_id[row["video_name"]] != "test"
    ]
    result: dict[str, Any] = {
        "split_ids": {key: len(value) for key, value in split_ids.items()},
        "split_id_sha256": {
            key: hashlib.sha256("\n".join(sorted(value)).encode("utf-8")).hexdigest()
            for key, value in split_ids.items()
        },
        "annotation_file_bytes": annotation_path.stat().st_size,
        "annotation_file_sha256": sha256(annotation_path),
        "annotation_rows": len(payload),
        "annotation_unique_video_names": len(set(ids)),
        "assigned_trainval_rows": len(selected),
        "unassigned_trainval_rows": len(payload) - len(selected),
        "annotation_test_id_matches": len(test_matches),
        "rows_by_split": {},
        "task_type_counts": {},
        "event_label_counts": {},
        "action_correctness_counts": {},
        "conversation_purpose_counts": {},
        "transcription_confidence_counts": {},
        "transcription_presence": {},
        "event_timing": {},
        "annotation_record_fields": sorted(payload[0]) if payload else [],
        "participant_or_pair_id_fields": [
            key for key in (sorted(payload[0]) if payload else [])
            if any(
                token in key.lower()
                for token in (
                    "participant",
                    "performer",
                    "instructor",
                    "speaker",
                    "pair",
                    "subject",
                )
            )
        ],
    }
    for split in ("train", "validation"):
        rows = [row for row in selected if split_for_id[row["video_name"]] == split]
        result["rows_by_split"][split] = len(rows)
        tasks: Counter[str] = Counter()
        event_labels: Counter[str] = Counter()
        correctness: Counter[str] = Counter()
        purposes: Counter[str] = Counter()
        confidence: Counter[str] = Counter()
        transcript_presence: Counter[str] = Counter()
        timing: Counter[str] = Counter()

        for row in rows:
            task_type = row.get("taskType")
            tasks[str(task_type) if isinstance(task_type, str) else "_missing"] += 1
            metadata = row.get("videoMetadata")
            duration_value = metadata.get("duration") if isinstance(metadata, dict) else None
            try:
                video_duration = float(duration_value)
            except (TypeError, ValueError):
                video_duration = math.nan
            events = row.get("events")
            if not isinstance(events, list):
                timing["non_list_events"] += 1
                continue
            for event in events:
                if not isinstance(event, dict):
                    timing["non_object_event"] += 1
                    continue
                label = event.get("label")
                event_labels[str(label) if isinstance(label, str) else "_missing"] += 1
                start, end = event.get("start"), event.get("end")
                try:
                    start_value, end_value = float(start), float(end)
                except (TypeError, ValueError):
                    timing["missing_or_non_numeric"] += 1
                    continue
                if not (math.isfinite(start_value) and math.isfinite(end_value)):
                    timing["non_finite"] += 1
                elif start_value < 0 or end_value <= start_value:
                    timing["non_positive_or_negative_interval"] += 1
                elif math.isfinite(video_duration) and end_value > video_duration + 0.05:
                    timing["past_video_duration_over_50ms"] += 1
                else:
                    timing["valid_with_available_duration"] += 1

                attributes = event.get("attributes")
                if not isinstance(attributes, dict):
                    attributes = {}
                if label == "Fine grained action":
                    correctness[
                        _bucket(attributes.get("Action Correctness"), ACTION_CORRECTNESS)
                    ] += 1
                if label == "Conversation":
                    purpose = attributes.get("Conversation Purpose")
                    purposes[_bucket(purpose, {
                        "instructor-start-conversation_follow-up instruction",
                        "instructor-start-conversation_describing high-level instruction",
                        "instructor-start-conversation_confirming the previous action",
                        "instructor-start-conversation_correct the wrong action",
                        "student-start-conversation_other",
                        "instructor-start-conversation_closing remarks",
                        "student-start-conversation_ask questions",
                        "instructor-start-conversation_opening remarks",
                        "instructor-reply-to-student_follow-up instruction",
                        "instructor-start-conversation_other",
                        "instructor-start-conversation_adjusting to capture better quality video",
                        "instructor-reply-to-student_confirming past or future action",
                        "instructor-reply-to-student_correct the wrong action",
                        "instructor-reply-to-student_other",
                    })] += 1
                    transcription = attributes.get("Transcription")
                    if not isinstance(transcription, str) or not transcription.strip():
                        transcript_presence["missing"] += 1
                    elif transcription.strip().lower() == "*unintelligible*":
                        transcript_presence["unintelligible_placeholder"] += 1
                    else:
                        transcript_presence["present"] += 1
                    confidence[_bucket(attributes.get("Transcription Confidence"), {
                        "none",
                        "high-confidence-transcription",
                        "medium-confidence-transcription",
                        "low-confidence-transcription",
                    })] += 1

        result["task_type_counts"][split] = dict(sorted(tasks.items()))
        result["event_label_counts"][split] = dict(sorted(event_labels.items()))
        result["action_correctness_counts"][split] = dict(sorted(correctness.items()))
        result["conversation_purpose_counts"][split] = dict(sorted(purposes.items()))
        result["transcription_confidence_counts"][split] = dict(sorted(confidence.items()))
        result["transcription_presence"][split] = dict(sorted(transcript_presence.items()))
        result["event_timing"][split] = dict(sorted(timing.items()))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-zip", type=Path, required=True)
    parser.add_argument("--trainval-annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = summarize_trainval(args.split_zip, args.trainval_annotations)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
