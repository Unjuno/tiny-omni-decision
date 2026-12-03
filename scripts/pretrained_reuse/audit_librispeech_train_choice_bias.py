"""Audit option-position and transcript-length clues in pinned LibriSpeech TRAIN."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

TRAIN_SHA256 = "a4d171d36237b44972361ccb0985889a98ddab47731173ddf2aca7ee3559e78c"
WORD_RE = re.compile(r"[A-Z]+(?:'[A-Z]+)?")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize(value: str) -> str:
    return " ".join(re.findall(r"[A-Z0-9']+", value.upper()))


def _expected_top_rule(scores: list[int], target_index: int, rule: str) -> float:
    if rule == "shortest":
        best = min(scores)
        winners = [index for index, score in enumerate(scores) if score == best]
    elif rule == "longest":
        best = max(scores)
        winners = [index for index, score in enumerate(scores) if score == best]
    elif rule == "median":
        median = statistics.median(scores)
        distance = min(abs(score - median) for score in scores)
        winners = [
            index
            for index, score in enumerate(scores)
            if abs(score - median) == distance
        ]
    else:
        raise ValueError(f"unknown deterministic heuristic: {rule}")
    return 1.0 / len(winners) if target_index in winners else 0.0


def exact_length_candidate_coverage(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Count source-grounded train transcripts usable as exact-length distractors."""
    records = []
    by_length_and_word: dict[tuple[int, str], set[int]] = defaultdict(set)
    for index, row in enumerate(rows):
        words = tuple(WORD_RE.findall(str(row.get("target_text", "")).upper()))
        if not words:
            raise ValueError("every source target must contain at least one word")
        record = {
            "sample_id": row.get("sample_id"),
            "speaker_id": row.get("speaker_id"),
            "chapter_id": row.get("chapter_id"),
            "words": set(words),
            "word_count": len(words),
            "normalized": normalize(" ".join(words)),
        }
        required_ids = ("sample_id", "speaker_id", "chapter_id")
        if not all(
            isinstance(record[key], str) and record[key] for key in required_ids
        ):
            raise ValueError("source target lacks sample, speaker, or chapter identity")
        records.append(record)
        for word in record["words"]:
            by_length_and_word[(record["word_count"], word)].add(index)

    counts: Counter[int] = Counter()
    eligible = 0
    for index, target in enumerate(records):
        possible: set[int] = set()
        for word in target["words"]:
            possible.update(by_length_and_word[(target["word_count"], word)])
        possible.discard(index)
        count = 0
        for candidate_index in possible:
            candidate = records[candidate_index]
            if (
                candidate["speaker_id"] == target["speaker_id"]
                or candidate["chapter_id"] == target["chapter_id"]
                or candidate["normalized"] == target["normalized"]
            ):
                continue
            ratio = min(len(target["normalized"]), len(candidate["normalized"])) / max(
                1, len(target["normalized"]), len(candidate["normalized"])
            )
            if ratio >= 0.65 and target["words"] & candidate["words"]:
                count += 1
        counts[min(count, 10)] += 1
        eligible += count >= 3
    return {
        "candidate_pool": "unique target transcripts from the pinned TRAIN examples only",
        "candidate_requirements": [
            "exactly equal word count",
            "different speaker and chapter",
            "different normalized transcript",
            "character length ratio at least 0.65",
            "at least one shared word",
        ],
        "per_target_candidate_count_histogram_capped_at_10": dict(sorted(counts.items())),
        "targets_with_at_least_three_eligible_distractors": eligible,
        "coverage": eligible / len(rows),
        "phonetic_similarity_ranking_performed": False,
    }


def audit_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("TRAIN examples are empty")
    seen_ids: set[str] = set()
    result: dict[str, Any] = {
        "rows": len(rows),
        "conditions": {},
        "exact_length_candidate_coverage": exact_length_candidate_coverage(rows),
    }
    for condition in ("random_distractors", "hard_distractors"):
        position_counts: Counter[int] = Counter()
        duplicate_option_rows = 0
        target_mismatch_count = 0
        target_word_deltas: list[float] = []
        target_char_deltas: list[float] = []
        target_word_ranks: Counter[int] = Counter()
        heuristic_scores = {
            f"{measure}_{rule}": 0.0
            for measure in ("words", "characters")
            for rule in ("shortest", "longest", "median")
        }
        for row in rows:
            sample_id = row.get("sample_id")
            target_index = row.get("target_index")
            options = row.get("options_by_condition", {}).get(condition)
            if (
                not isinstance(sample_id, str)
                or sample_id in seen_ids
                or not isinstance(target_index, int)
                or not isinstance(options, list)
                or len(options) != 4
                or not 0 <= target_index < 4
            ):
                raise ValueError("malformed or duplicate pinned TRAIN example")
            seen_ids.add(sample_id)
            position_counts[target_index] += 1
            normalized_options = [normalize(str(option)) for option in options]
            duplicate_option_rows += len(normalized_options) != len(set(normalized_options))
            target_mismatch_count += (
                normalized_options[target_index] != normalize(str(row.get("target_text", "")))
            )
            word_counts = [len(WORD_RE.findall(str(option).upper())) for option in options]
            char_counts = [len(normalize(str(option))) for option in options]
            other_word_counts = [
                value for index, value in enumerate(word_counts) if index != target_index
            ]
            other_char_counts = [
                value for index, value in enumerate(char_counts) if index != target_index
            ]
            target_word_deltas.append(
                word_counts[target_index] - statistics.mean(other_word_counts)
            )
            target_char_deltas.append(
                char_counts[target_index] - statistics.mean(other_char_counts)
            )
            target_word_ranks[
                1
                + sum(
                    value < word_counts[target_index]
                    for index, value in enumerate(word_counts)
                    if index != target_index
                )
            ] += 1
            for measure, scores in (("words", word_counts), ("characters", char_counts)):
                for rule in ("shortest", "longest", "median"):
                    key = f"{measure}_{rule}"
                    heuristic_scores[key] += _expected_top_rule(scores, target_index, rule)
        result["conditions"][condition] = {
            "target_index_counts": dict(sorted(position_counts.items())),
            "within_question_duplicate_option_rows": duplicate_option_rows,
            "target_text_mismatch_count": target_mismatch_count,
            "target_wordcount_rank_low_to_high": dict(sorted(target_word_ranks.items())),
            "target_minus_mean_distractor_word_count": {
                "mean": statistics.mean(target_word_deltas),
                "median": statistics.median(target_word_deltas),
                "min": min(target_word_deltas),
                "max": max(target_word_deltas),
            },
            "target_minus_mean_distractor_character_count": {
                "mean": statistics.mean(target_char_deltas),
                "median": statistics.median(target_char_deltas),
            },
            "length_only_expected_accuracy_with_uniform_tie_break": {
                key: score / len(rows) for key, score in heuristic_scores.items()
            },
        }
        seen_ids.clear()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    digest = sha256_file(args.train_jsonl)
    if digest != TRAIN_SHA256:
        raise ValueError("TRAIN JSONL does not match the frozen train-only pin")
    rows = [
        json.loads(line)
        for line in args.train_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(rows) != 13_902:
        raise ValueError("frozen TRAIN JSONL row count changed")
    result = {
        "scope": "pinned LibriSpeech train-clean-100 task TRAIN JSONL only",
        "train_sha256": digest,
        "audit": audit_rows(rows),
        "interpretation_limit": (
            "Length heuristics are in-sample data diagnostics, not validation/model results."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
