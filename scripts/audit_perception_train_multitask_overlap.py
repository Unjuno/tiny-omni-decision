"""Audit exact train-label alignment for Perception Test auxiliary tasks.

This audit reads only the official training annotation archives and the frozen
MCQA training corpus. It never reads validation or test annotation archives.
The all-task JSON is streamed one video record at a time to bound memory use.
"""

from __future__ import annotations

import argparse
import codecs
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, BinaryIO

SOURCE_REVISION = "3938d2f1ba3a6b502025741cea4cd73c7b3bdfaf"
SOURCE_README_BLOB_SHA1 = "505cd675d6759962202747c2fd4970074a027df4"
SOURCE_LICENSE_BLOB_SHA1 = "d645695673349e3947e8e5ae42332d0ac3164cd7"
ALL_TRAIN_ARCHIVE_URL = (
    "https://storage.googleapis.com/dm-perception-test/zip_data/train_annotations.zip"
)
ALL_TRAIN_ARCHIVE_SHA256 = "9eaa6aad3fabdf4cde4955f333cfddf3b9e6839c5abcb271afa410870f640d78"
ALL_TRAIN_JSON_SHA256 = "3abddf196dc4a1fc0c601ef96010f57506531c2975027b611af14e5d2913ab76"
MCQA_TRAIN_ARCHIVE_SHA256 = "e28bfb68f2b5de827bb76053f9415261e057b29f33cf18174f234535e4dcf073"
MCQA_TRAIN_JSON_MEMBER = "mc_question_train.json"
ALL_TRAIN_JSON_MEMBER = "all_train.json"
TASK_FIELDS = (
    "action_localisation",
    "sound_localisation",
    "object_tracking",
    "point_tracking",
    "grounded_question",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class StreamingJsonObject:
    """Iterate a top-level JSON object without retaining all values in memory."""

    def __init__(self, stream: BinaryIO) -> None:
        self._stream = stream
        self._decoder = json.JSONDecoder()
        self._utf8 = codecs.getincrementaldecoder("utf-8")()
        self._buffer = ""
        self._position = 0
        self._eof = False
        self.sha256 = hashlib.sha256()
        self.byte_count = 0

    def _fill(self) -> bool:
        chunk = self._stream.read(1 << 20)
        if not chunk:
            self._eof = True
            self._buffer += self._utf8.decode(b"", final=True)
            return False
        self.sha256.update(chunk)
        self.byte_count += len(chunk)
        self._buffer += self._utf8.decode(chunk)
        return True

    def _skip_whitespace(self) -> None:
        while True:
            while self._position < len(self._buffer) and self._buffer[
                self._position
            ].isspace():
                self._position += 1
            if self._position < len(self._buffer) or self._eof:
                return
            self._fill()

    def _decode_value(self) -> Any:
        while True:
            try:
                value, end = self._decoder.raw_decode(self._buffer, self._position)
            except json.JSONDecodeError:
                if not self._fill():
                    raise
            else:
                self._position = end
                return value

    def items(self):
        self._skip_whitespace()
        if self._position >= len(self._buffer) or self._buffer[self._position] != "{":
            raise ValueError("all_train.json must contain a top-level JSON object")
        self._position += 1
        while True:
            self._skip_whitespace()
            if self._position >= len(self._buffer):
                raise ValueError("unexpected end of all_train.json")
            if self._buffer[self._position] == "}":
                self._position += 1
                return
            if self._buffer[self._position] == ",":
                self._position += 1
                self._skip_whitespace()
            key = self._decode_value()
            if not isinstance(key, str):
                raise ValueError("all_train.json video IDs must be strings")
            self._skip_whitespace()
            if (
                self._position >= len(self._buffer)
                or self._buffer[self._position] != ":"
            ):
                raise ValueError("missing key/value separator in all_train.json")
            self._position += 1
            self._skip_whitespace()
            value = self._decode_value()
            yield key, value
            self._buffer = self._buffer[self._position :]
            self._position = 0


def _load_mcqa_train(path: Path, expected_sha256: str | None) -> dict[str, Any]:
    if expected_sha256 and sha256_file(path) != expected_sha256:
        raise ValueError("MCQA train annotation archive SHA-256 mismatch")
    with zipfile.ZipFile(path) as archive:
        if archive.namelist() != [MCQA_TRAIN_JSON_MEMBER]:
            raise ValueError("unexpected MCQA train archive members")
        value = json.loads(archive.read(MCQA_TRAIN_JSON_MEMBER))
    if not isinstance(value, dict) or not value:
        raise ValueError("MCQA train annotations must be a non-empty video mapping")
    return value


def _corpus_rows_by_video(path: Path) -> tuple[dict[str, dict[int, dict[str, Any]]], str]:
    rows = read_jsonl(path)
    by_video: dict[str, dict[int, dict[str, Any]]] = {}
    for row in rows:
        if row.get("source_split") != "train":
            raise ValueError("frozen corpus train file contains a non-train source row")
        video_id = str(row.get("video_id", ""))
        question_id = row.get("question_id")
        if not video_id or type(question_id) is not int:
            raise ValueError("frozen corpus row lacks video/question identity")
        questions = by_video.setdefault(video_id, {})
        if question_id in questions:
            raise ValueError("duplicate video/question ID in frozen corpus train")
        questions[question_id] = row
    if not by_video:
        raise ValueError("frozen corpus train file is empty")
    return by_video, sha256_file(path)


def _validate_mcqa_rows(
    video_id: str,
    source_questions: list[dict[str, Any]],
    corpus_questions: dict[int, dict[str, Any]],
) -> None:
    if len(source_questions) != len(corpus_questions):
        raise ValueError(f"MCQA question count mismatch for {video_id}")
    for question in source_questions:
        question_id = question.get("id")
        row = corpus_questions.get(question_id)
        if row is None:
            raise ValueError(
                f"MCQA question ID missing from frozen corpus: {video_id}:{question_id}"
            )
        expected = {
            "question": question.get("question"),
            "options": question.get("options"),
            "target": question.get("answer_id"),
            "reasoning_type": question.get("reasoning"),
            "area": question.get("area"),
            "tags": question.get("tag"),
        }
        if any(row.get(field) != value for field, value in expected.items()):
            raise ValueError(f"MCQA source/corpus content mismatch: {video_id}:{question_id}")


def _action_sample_coverage(
    metadata: dict[str, Any], annotations: Any
) -> tuple[dict[str, int], Counter[str], dict[str, Counter[str]]]:
    """Check action interval geometry and intersection with the extractor's 8 frames."""
    stats: Counter[str] = Counter()
    labels: Counter[str] = Counter()
    label_coverage: dict[str, Counter[str]] = {}
    if not isinstance(annotations, list) or not annotations:
        return stats, labels, label_coverage
    stats["videos_with_action_labels"] = 1
    frame_count = metadata.get("num_frames")
    if type(frame_count) is not int or frame_count < 1:
        stats["videos_with_invalid_frame_count"] = 1
        stats["segments_total"] = len(annotations)
        stats["segments_invalid"] = len(annotations)
        return stats, labels, label_coverage

    sampled = _uniform_indices(frame_count)
    frame_rate = metadata.get("frame_rate")
    any_hit = False
    for annotation in annotations:
        stats["segments_total"] += 1
        if not isinstance(annotation, dict):
            stats["segments_invalid"] += 1
            continue
        frame_ids = annotation.get("frame_ids")
        timestamps = annotation.get("timestamps")
        label_id = annotation.get("label_id")
        valid = (
            type(label_id) is int
            and isinstance(frame_ids, list)
            and len(frame_ids) == 2
            and all(type(value) is int for value in frame_ids)
            and isinstance(timestamps, list)
            and len(timestamps) == 2
            and all(type(value) in (int, float) for value in timestamps)
        )
        if valid:
            start, end = frame_ids
            time_start, time_end = timestamps
            valid = (
                0 <= start <= end < frame_count
                and 0 <= time_start <= time_end
            )
        if not valid:
            stats["segments_invalid"] += 1
            continue

        stats["segments_valid"] += 1
        label = str(annotation.get("label", label_id))
        labels[label] += 1
        label_coverage.setdefault(label, Counter())["segments"] += 1
        if type(frame_rate) in (int, float) and frame_rate > 0:
            clock_mismatch = False
            for frame, timestamp in zip(frame_ids, timestamps, strict=True):
                stats["timestamp_frame_endpoints"] += 1
                delta_frames = abs(frame - timestamp * frame_rate / 1_000_000)
                if delta_frames <= 0.5:
                    stats["timestamp_endpoints_within_half_frame"] += 1
                else:
                    stats["timestamp_frame_endpoint_mismatches"] += 1
                    clock_mismatch = True
            if clock_mismatch:
                stats["segments_with_timestamp_frame_mismatch"] += 1
        else:
            stats["segments_without_usable_frame_rate"] += 1
        if any(start <= index <= end for index in sampled):
            stats["segments_hit_by_sampled_frame"] += 1
            label_coverage[label]["hit"] += 1
            any_hit = True
        else:
            stats["segments_without_sampled_frame"] += 1
    if any_hit:
        stats["videos_with_any_sampled_action_frame"] = 1
    return stats, labels, label_coverage


def _uniform_indices(frame_count: int, requested: int = 8) -> list[int]:
    """Match Path A's endpoint-inclusive frame sampler without loading its model code."""
    if frame_count < 1 or requested < 1:
        raise ValueError("frame counts must be positive")
    if requested == 1:
        return [0]
    step = (frame_count - 1) / (requested - 1)
    return [round(index * step) for index in range(requested)]


def audit_training_alignment(
    *,
    all_train_archive: Path,
    mcqa_train_archive: Path,
    frozen_corpus_train: Path,
    expected_all_train_sha256: str | None = ALL_TRAIN_ARCHIVE_SHA256,
    expected_all_train_json_sha256: str | None = ALL_TRAIN_JSON_SHA256,
    expected_mcqa_sha256: str | None = MCQA_TRAIN_ARCHIVE_SHA256,
) -> dict[str, Any]:
    """Compare pinned MCQA rows to all-task labels and count aligned train targets."""
    all_archive_sha256 = sha256_file(all_train_archive)
    if expected_all_train_sha256 and all_archive_sha256 != expected_all_train_sha256:
        raise ValueError("all-task train annotation archive SHA-256 mismatch")
    mcqa_archive_sha256 = sha256_file(mcqa_train_archive)
    corpus_by_video, corpus_sha256 = _corpus_rows_by_video(frozen_corpus_train)
    mcqa_by_video = _load_mcqa_train(mcqa_train_archive, expected_mcqa_sha256)
    if set(corpus_by_video) != set(mcqa_by_video):
        raise ValueError("frozen corpus and MCQA annotation video IDs differ")

    task_videos: Counter[str] = Counter()
    task_annotations: Counter[str] = Counter()
    action_geometry: Counter[str] = Counter()
    action_labels: Counter[str] = Counter()
    action_label_coverage: dict[str, Counter[str]] = {}
    seen_mcqa_videos = 0
    seen_all_videos = 0
    with zipfile.ZipFile(all_train_archive) as archive:
        if archive.namelist() != [ALL_TRAIN_JSON_MEMBER]:
            raise ValueError("unexpected all-task train archive members")
        with archive.open(ALL_TRAIN_JSON_MEMBER) as stream:
            reader = StreamingJsonObject(stream)
            for video_id, value in reader.items():
                seen_all_videos += 1
                if not isinstance(value, dict):
                    raise ValueError("all-task train video record must be an object")
                metadata = value.get("metadata", {})
                if metadata.get("video_id") != video_id or metadata.get("split") != "train":
                    raise ValueError(f"all-task train metadata identity mismatch: {video_id}")
                if video_id not in mcqa_by_video:
                    continue
                seen_mcqa_videos += 1
                source_questions = value.get("mc_question", [])
                pinned_questions = mcqa_by_video[video_id].get("mc_question", [])
                if source_questions != pinned_questions:
                    raise ValueError(f"all-task/MCQA annotation mismatch: {video_id}")
                _validate_mcqa_rows(
                    video_id, source_questions, corpus_by_video[video_id]
                )
                for task in TASK_FIELDS:
                    annotations = value.get(task, [])
                    if annotations:
                        if not isinstance(annotations, list):
                            raise ValueError(f"task annotations must be lists: {task}")
                        task_videos[task] += 1
                        task_annotations[task] += len(annotations)
                        if task == "action_localisation":
                            geometry, labels, label_coverage = _action_sample_coverage(
                                metadata, annotations
                            )
                            action_geometry.update(geometry)
                            action_labels.update(labels)
                            for label, counts in label_coverage.items():
                                action_label_coverage.setdefault(label, Counter()).update(
                                    counts
                                )
            all_train_json_sha256 = reader.sha256.hexdigest()
            all_train_json_bytes = reader.byte_count

    if expected_all_train_json_sha256 and all_train_json_sha256 != expected_all_train_json_sha256:
        raise ValueError("decompressed all-task train JSON SHA-256 mismatch")
    if seen_mcqa_videos != len(mcqa_by_video):
        raise ValueError("all-task train archive is missing MCQA train video IDs")
    if seen_mcqa_videos != len(corpus_by_video):
        raise ValueError("all-task train video coverage differs from frozen MCQA train")

    return {
        "status": "PASS_PERCEPTION_TRAIN_MULTITASK_ALIGNMENT",
        "scope": "training annotations only; validation and test archives were not opened",
        "source": {
            "repository": "google-deepmind/perception_test",
            "revision": SOURCE_REVISION,
            "readme_blob_sha1": SOURCE_README_BLOB_SHA1,
            "license_blob_sha1": SOURCE_LICENSE_BLOB_SHA1,
            "non_software_materials_license": "CC-BY-4.0",
            "all_train_archive_url": ALL_TRAIN_ARCHIVE_URL,
            "all_train_archive_sha256": all_archive_sha256,
            "all_train_json_sha256": all_train_json_sha256,
            "all_train_json_bytes": all_train_json_bytes,
            "mcqa_train_archive_sha256": mcqa_archive_sha256,
            "frozen_corpus_train_sha256": corpus_sha256,
        },
        "all_task_train_video_records": seen_all_videos,
        "matched_mcqa_train_videos": seen_mcqa_videos,
        "exact_mcqa_questions_matched_to_frozen_corpus": sum(
            len(rows) for rows in corpus_by_video.values()
        ),
        "aligned_auxiliary_train_tasks": {
            task: {
                "videos": task_videos[task],
                "annotations": task_annotations[task],
            }
            for task in TASK_FIELDS
        },
        "action_localisation_8_frame_coverage": {
            **dict(action_geometry),
            "segment_sample_coverage_fraction": (
                action_geometry["segments_hit_by_sampled_frame"]
                / action_geometry["segments_valid"]
                if action_geometry["segments_valid"]
                else None
            ),
            "unique_action_labels": len(action_labels),
            "top_10_action_labels": action_labels.most_common(10),
            "per_label_coverage": [
                {
                    "label": label,
                    "segments": counts["segments"],
                    "hit_by_sampled_frame": counts["hit"],
                    "coverage_fraction": counts["hit"] / counts["segments"],
                }
                for label, counts in sorted(action_label_coverage.items())
            ],
            "frame_sampling": "same 8 uniform endpoint-inclusive indices as Path A extractor",
            "interval_intersection": "inclusive frame_ids start and end",
            "timestamp_frame_relation": (
                "interpret timestamps as microseconds; compare each endpoint with "
                "frame_id / metadata.frame_rate within 0.5 frame"
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--all-train-archive", type=Path, required=True)
    parser.add_argument("--mcqa-train-archive", type=Path, required=True)
    parser.add_argument("--frozen-corpus-train", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit_training_alignment(
        all_train_archive=args.all_train_archive,
        mcqa_train_archive=args.mcqa_train_archive,
        frozen_corpus_train=args.frozen_corpus_train,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
