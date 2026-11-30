"""Pure-Python integrity gates for the frozen LibriSpeech 100h task corpus."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


def normalize_transcript(value: str) -> str:
    return " ".join(re.sub(r"[^A-Z0-9']+", " ", value.upper()).split())


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def validate_frozen_task_splits(
    corpus_rows: list[dict[str, Any]],
    train_examples: list[dict[str, Any]],
    validation_examples: list[dict[str, Any]],
) -> dict[str, Any]:
    """Reject broken source links, cross-split distractors, and content leakage."""
    source: dict[str, dict[str, Any]] = {}
    for row in corpus_rows:
        sample_id = row.get("sample_id")
        split = row.get("split")
        if not isinstance(sample_id, str) or split not in {"train", "validation"}:
            raise ValueError("invalid source sample identity or split")
        if sample_id in source:
            raise ValueError("duplicate source sample identity")
        source[sample_id] = row

    examples_by_split = {"train": train_examples, "validation": validation_examples}
    content_by_split: dict[str, set[str]] = {"train": set(), "validation": set()}
    speakers_by_split: dict[str, set[str]] = {"train": set(), "validation": set()}
    chapters_by_split: dict[str, set[tuple[str, str]]] = {
        "train": set(),
        "validation": set(),
    }
    assets_by_split: dict[str, set[str]] = {"train": set(), "validation": set()}
    seen_targets: dict[str, set[str]] = {"train": set(), "validation": set()}
    for split, examples in examples_by_split.items():
        for example in examples:
            target_id = example.get("sample_id")
            target_source = source.get(target_id)
            if target_source is None or target_source["split"] != split:
                raise ValueError("target sample missing or assigned to the wrong split")
            target_text = normalize_transcript(str(example.get("target_text", "")))
            if (
                not target_text
                or target_text != normalize_transcript(target_source["normalized_text"])
            ):
                raise ValueError("target text does not match its source transcript")
            if target_id in seen_targets[split]:
                raise ValueError("duplicate task target in split")
            seen_targets[split].add(target_id)
            content_by_split[split].add(target_text)
            speakers_by_split[split].add(str(target_source["speaker_id"]))
            chapters_by_split[split].add(
                (str(target_source["speaker_id"]), str(target_source["chapter_id"]))
            )
            assets_by_split[split].add(str(target_source["audio_asset_id"]))

            if example.get("speaker_id") != target_source["speaker_id"]:
                raise ValueError("task speaker metadata differs from source")
            if example.get("chapter_id") != target_source["chapter_id"]:
                raise ValueError("task chapter metadata differs from source")
            target_index = example.get("target_index")
            conditions = example.get("options_by_condition")
            distractors = example.get("distractor_ids_by_condition")
            if not isinstance(target_index, int) or not isinstance(conditions, dict):
                raise ValueError("task target or options are malformed")
            if set(conditions) != {"hard_distractors", "random_distractors"}:
                raise ValueError("unexpected distractor conditions")
            if not isinstance(distractors, dict) or set(distractors) != set(conditions):
                raise ValueError("distractor source IDs do not match conditions")
            for condition, options in conditions.items():
                ids = distractors[condition]
                if len(options) != 4 or len(ids) != 3 or len(set(ids)) != 3:
                    raise ValueError(
                        "each condition must have one target and three unique distractors"
                    )
                if target_index not in range(4) or options[target_index] != example["target_text"]:
                    raise ValueError("target option position does not match target text")
                if len({normalize_transcript(text) for text in options}) != 4:
                    raise ValueError("duplicate option content")
                expected = {normalize_transcript(example["target_text"])}
                for distractor_id in ids:
                    distractor = source.get(distractor_id)
                    if distractor is None or distractor["split"] != split:
                        raise ValueError("distractor missing or crosses split boundary")
                    expected.add(normalize_transcript(distractor["normalized_text"]))
                if {normalize_transcript(text) for text in options} != expected:
                    raise ValueError("distractor options do not match their pinned source IDs")

    if content_by_split["train"] & content_by_split["validation"]:
        raise ValueError("normalized target content crosses train/validation")
    if speakers_by_split["train"] & speakers_by_split["validation"]:
        raise ValueError("speaker identity crosses train/validation")
    if chapters_by_split["train"] & chapters_by_split["validation"]:
        raise ValueError("chapter identity crosses train/validation")
    if assets_by_split["train"] & assets_by_split["validation"]:
        raise ValueError("audio asset identity crosses train/validation")
    return {
        "train_examples": len(train_examples),
        "validation_examples": len(validation_examples),
        "train_unique_target_content": len(content_by_split["train"]),
        "validation_unique_target_content": len(content_by_split["validation"]),
        "train_speakers": len(speakers_by_split["train"]),
        "validation_speakers": len(speakers_by_split["validation"]),
        "train_chapters": len(chapters_by_split["train"]),
        "validation_chapters": len(chapters_by_split["validation"]),
        "train_assets": len(assets_by_split["train"]),
        "validation_assets": len(assets_by_split["validation"]),
        "cross_split_speaker_overlap": 0,
        "cross_split_chapter_overlap": 0,
        "cross_split_audio_asset_overlap": 0,
        "cross_split_normalized_target_overlap": 0,
    }


def validate_saved_predictions(
    predictions: list[dict[str, Any]],
    validation_examples: list[dict[str, Any]],
    *,
    arms: tuple[str, ...],
) -> dict[str, Any]:
    """Check prediction coverage, row pairing, options, and finite probabilities."""
    conditions = ("random_distractors", "hard_distractors")
    expected = {
        (arm, condition, str(example["sample_id"])): example
        for arm in arms
        for condition in conditions
        for example in validation_examples
    }
    seen: set[tuple[str, str, str]] = set()
    for row in predictions:
        arm = row.get("arm")
        condition = row.get("condition")
        audio_file = row.get("audio_file")
        if not isinstance(audio_file, str) or not audio_file.endswith(".flac"):
            raise ValueError("prediction row has invalid audio identity")
        sample_id = audio_file[:-5]
        key = (arm, condition, sample_id)
        example = expected.get(key)
        if example is None or key in seen:
            raise ValueError("prediction identity is unexpected or duplicated")
        seen.add(key)
        if (
            row.get("target_index") != example["target_index"]
            or row.get("options") != example["options_by_condition"][condition]
        ):
            raise ValueError("saved prediction target/options differ from frozen validation data")
        probabilities = row.get("probabilities")
        if (
            not isinstance(probabilities, list)
            or len(probabilities) != 4
            or any(
                not isinstance(value, (int, float)) or not 0 <= value <= 1
                for value in probabilities
            )
            or abs(sum(probabilities) - 1.0) > 1e-5
        ):
            raise ValueError("saved option probabilities are malformed")
        predicted = max(range(4), key=probabilities.__getitem__)
        if row.get("prediction_index") != predicted:
            raise ValueError("saved prediction index differs from probability argmax")
    if seen != set(expected):
        raise ValueError(f"saved predictions omit {len(set(expected) - seen)} expected rows")
    return {
        "rows": len(predictions),
        "examples_per_arm_condition": len(validation_examples),
        "arms": list(arms),
        "conditions": list(conditions),
        "duplicate_identity_rows": 0,
        "unexpected_or_missing_rows": 0,
        "probability_integrity": "finite, four-option, normalized, argmax-consistent",
    }
