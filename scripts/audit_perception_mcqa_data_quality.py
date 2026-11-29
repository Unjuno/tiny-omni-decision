"""Aggregate-only quality/exposure audit for pinned Perception Test MCQA."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import unicodedata
import zipfile
from pathlib import Path
from typing import Any

SOURCE_REVISION = "3938d2f1ba3a6b502025741cea4cd73c7b3bdfaf"
TRAIN_SHA256 = "e28bfb68f2b5de827bb76053f9415261e057b29f33cf18174f234535e4dcf073"
VALID_SHA256 = "3f3ebb388b042e35d5c07fa6e2404d78feb63e4e477740948fc92dfc83c480ad"
VIDEO_ID_RE = re.compile(r"video_\d+")
EXPOSURE_PATH_RE = re.compile(r"(?i)(valid|validation|eval|evaluation|holdout)")
SKIP_DIRS = {"env", ".venv", "site-packages", "__pycache__", "node_modules"}
MAX_JSON_BYTES = 20_000_000


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalized_text(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(re.findall(r"\w+", value, flags=re.UNICODE))


def _sha256_ids(video_ids: set[str]) -> str:
    return hashlib.sha256("\n".join(sorted(video_ids)).encode("utf-8")).hexdigest()


def _nested_video_ids(value: Any):
    if isinstance(value, dict):
        for key, child in value.items():
            if key.lower() in {
                "video_id",
                "source_video_id",
                "video_ids",
                "source_video_ids",
            }:
                if isinstance(child, str):
                    yield from VIDEO_ID_RE.findall(child)
                elif isinstance(child, list):
                    for item in child:
                        if isinstance(item, str):
                            yield from VIDEO_ID_RE.findall(item)
            else:
                yield from _nested_video_ids(child)
    elif isinstance(value, list):
        for child in value:
            yield from _nested_video_ids(child)


def collect_prior_exposure_ids(artifact_root: Path) -> tuple[set[str], dict[str, int]]:
    """Collect exact video IDs from prior validation/evaluation artifact paths."""
    exposed: set[str] = set()
    counts = {"files_scanned": 0, "json_metadata_parsed": 0}
    for root in artifact_root.iterdir():
        if not root.is_dir() or not root.name.lower().startswith("perception-"):
            continue
        for current, dirs, files in os.walk(root):
            dirs[:] = [name for name in dirs if name.lower() not in SKIP_DIRS]
            relative_parts = Path(current).relative_to(root).parts
            is_exposure_path = bool(EXPOSURE_PATH_RE.search(root.name)) or any(
                EXPOSURE_PATH_RE.search(part) for part in relative_parts
            )
            if not is_exposure_path:
                continue
            for filename in files:
                path = Path(current) / filename
                counts["files_scanned"] += 1
                ids = set(VIDEO_ID_RE.findall(filename))
                if path.suffix.lower() == ".json" and path.stat().st_size <= MAX_JSON_BYTES:
                    try:
                        payload = json.loads(path.read_text(encoding="utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        payload = None
                    if payload is not None:
                        counts["json_metadata_parsed"] += 1
                        ids.update(_nested_video_ids(payload))
                exposed.update(ids)
    return exposed, counts


def _split_summary(records: dict[str, Any], video_ids: set[str], split: str):
    questions = []
    question_templates: set[str] = set()
    question_option_answers: dict[tuple[str, tuple[str, ...]], list[str]] = {}
    duplicate_option_rows = 0
    answer_positions = collections.Counter()
    reasoning = collections.Counter()
    areas = collections.Counter()
    duplicate_ids = 0

    for video_id in sorted(video_ids):
        record = records[video_id]
        metadata = record.get("metadata", {})
        if metadata.get("split") != split or metadata.get("video_id") != video_id:
            raise ValueError(f"{split} metadata identity mismatch")
        seen_ids: set[Any] = set()
        for question in record.get("mc_question", []):
            required_fields = {
                "id",
                "question",
                "options",
                "answer_id",
                "reasoning",
                "area",
                "tag",
            }
            if not required_fields <= question.keys() or type(question["id"]) is not int:
                raise ValueError(f"missing or invalid question metadata in {split}")
            qid = question.get("id")
            if qid in seen_ids:
                duplicate_ids += 1
            seen_ids.add(qid)
            options = question.get("options")
            answer_id = question.get("answer_id")
            prompt = normalized_text(question.get("question", ""))
            if (
                not prompt
                or not isinstance(options, list)
                or len(options) != 3
                or any(not isinstance(option, str) for option in options)
                or type(answer_id) is not int
                or not 0 <= answer_id < len(options)
                or not isinstance(question["reasoning"], str)
                or not isinstance(question["area"], str)
                or not isinstance(question["tag"], list)
            ):
                raise ValueError(f"invalid MCQA row in {split}")
            normalized_options = [normalized_text(option) for option in options]
            if any(not option for option in normalized_options):
                raise ValueError(f"empty normalized option in {split}")
            if len(set(normalized_options)) != len(normalized_options):
                duplicate_option_rows += 1
            key = (prompt, tuple(sorted(normalized_options)))
            question_option_answers.setdefault(key, []).append(normalized_options[answer_id])
            question_templates.add(prompt)
            answer_positions[answer_id] += 1
            reasoning[str(question.get("reasoning"))] += 1
            areas[str(question.get("area"))] += 1
            questions.append(question)

    return {
        "video_count": len(video_ids),
        "question_count": len(questions),
        "within_video_duplicate_question_ids": duplicate_ids,
        "duplicate_option_rows_after_normalization": duplicate_option_rows,
        "answer_position_counts": dict(sorted(answer_positions.items())),
        "normalized_prompt_unique_count": len(question_templates),
        "reasoning_counts": dict(sorted(reasoning.items())),
        "area_counts": dict(sorted(areas.items())),
        "question_option_answers": question_option_answers,
    }


def audit_annotations(
    train: dict[str, Any], valid: dict[str, Any], exposed_valid_ids: set[str]
) -> dict[str, Any]:
    train_ids = set(train)
    valid_ids = set(valid)
    if train_ids & valid_ids:
        raise ValueError("official train/validation video IDs overlap")
    if not exposed_valid_ids <= valid_ids:
        raise ValueError("exposure inventory contains IDs outside official validation")
    clean_valid_ids = valid_ids - exposed_valid_ids
    train_summary = _split_summary(train, train_ids, "train")
    valid_summary = _split_summary(valid, clean_valid_ids, "valid")

    train_templates = {
        normalized_text(question["question"])
        for video_id in train_ids
        for question in train[video_id].get("mc_question", [])
    }
    valid_templates = {
        normalized_text(question["question"])
        for video_id in clean_valid_ids
        for question in valid[video_id].get("mc_question", [])
    }
    train_pairs = train_summary.pop("question_option_answers")
    valid_pairs = valid_summary.pop("question_option_answers")
    shared_pairs = set(train_pairs) & set(valid_pairs)
    discordant_pairs = sum(
        any(
            train_answer != valid_answer
            for train_answer in train_pairs[key]
            for valid_answer in valid_pairs[key]
        )
        for key in shared_pairs
    )

    return {
        "format": "perception_test_mcqa_data_quality_audit_v2",
        "source_revision": SOURCE_REVISION,
        "official_video_id_counts": {
            "train": len(train_ids),
            "validation": len(valid_ids),
            "train_validation_overlap": 0,
            "train_ids_sha256_sorted": _sha256_ids(train_ids),
            "validation_ids_sha256_sorted": _sha256_ids(valid_ids),
        },
        "prior_exposure": {
            "validation_video_ids_exposed": len(exposed_valid_ids),
            "remaining_exact_id_unexposed_validation_video_ids": len(clean_valid_ids),
            "remaining_exact_id_unexposed_validation_questions": valid_summary["question_count"],
            "remaining_exact_id_unexposed_validation_ids_sha256_sorted": _sha256_ids(
                clean_valid_ids
            ),
            "limits": [
                "Exact video IDs only; parent filming-script/participant IDs are unavailable.",
                "This remaining subset is development validation, not a blind audit.",
            ],
        },
        "splits": {"train": train_summary, "remaining_validation": valid_summary},
        "cross_split_overlap": {
            "shared_normalized_question_templates": len(train_templates & valid_templates),
            "train_normalized_question_templates": len(train_templates),
            "remaining_validation_normalized_question_templates": len(valid_templates),
            "shared_exact_question_and_option_sets": len(shared_pairs),
            "train_instances_on_shared_question_option_sets": sum(
                len(train_pairs[key]) for key in shared_pairs
            ),
            "remaining_validation_instances_on_shared_question_option_sets": sum(
                len(valid_pairs[key]) for key in shared_pairs
            ),
            "shared_sets_with_any_cross_split_correct_option_disagreement": discordant_pairs,
        },
        "interpretation": [
            "Repeated prompts and exact option sets are part of the designed task; correctness can "
            "vary with video content. This supports a video-grounding test for those rows, "
            "but does "
            "not certify label correctness.",
            "Question-template overlap means this does not test generalization to unseen "
            "linguistic "
            "templates.",
            "Reasoning strata, especially predictive and counterfactual, need separate uncertainty "
            "reporting because their counts are small.",
            "No model was trained or scored; no media, official test, or sealed audit was opened.",
        ],
    }


def _load_pinned_split(source: Path, split: str, expected_sha: str):
    archive_path = source / f"{split}_annotations"
    if sha256_file(archive_path) != expected_sha:
        raise ValueError(f"unexpected pinned {split} annotation archive")
    member = f"mc_question_{split}.json"
    with zipfile.ZipFile(archive_path) as archive:
        if archive.namelist() != [member]:
            raise ValueError(f"unexpected {split} archive members")
        return json.loads(archive.read(member))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("fresh output path required")
    train = _load_pinned_split(args.source, "train", TRAIN_SHA256)
    valid = _load_pinned_split(args.source, "valid", VALID_SHA256)
    if len(train) != 1955 or len(valid) != 5260:
        raise ValueError("pinned source split counts changed")
    exposed_ids, scan_counts = collect_prior_exposure_ids(args.artifact_root)
    exposed_valid_ids = exposed_ids & set(valid)
    report = audit_annotations(train, valid, exposed_valid_ids)
    report["source_hashes"] = {
        "train_annotation_archive_sha256": TRAIN_SHA256,
        "valid_annotation_archive_sha256": VALID_SHA256,
        "audit_code_sha256": sha256_file(Path(__file__)),
    }
    report["exposure_scan"] = {
        **scan_counts,
        "exact_exposed_video_ids_found": len(exposed_ids),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "splits"}))


if __name__ == "__main__":
    main()
