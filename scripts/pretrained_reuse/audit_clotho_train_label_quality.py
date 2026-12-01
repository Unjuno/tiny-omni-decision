"""Audit Clotho-AQA TRAIN-only vote quality without fitting a model.

Input is the previously frozen eligible-training-questions.json artifact.
This script never reads validation/test partitions, acquires media, filters
examples, or changes the preregistered majority-vote target.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def normalize_question(text: str) -> str:
    """Normalize whitespace and case for descriptive template counts only."""
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"\s+", " ", text).strip()


def audit_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Return source-group and annotator-vote diagnostics for TRAIN rows."""
    if not rows:
        raise ValueError("TRAIN input has no eligible rows")

    clip_uploaders: dict[str, set[str]] = defaultdict(set)
    question_clips: dict[str, set[str]] = defaultdict(set)
    uploader_clips: dict[str, set[str]] = defaultdict(set)
    uploader_labels: dict[str, Counter[str]] = defaultdict(Counter)
    vote_patterns: Counter[str] = Counter()
    class_counts: Counter[str] = Counter()

    for row in rows:
        clip = str(row["file_name"])
        uploader = str(row["uploader"])
        question = normalize_question(str(row["question"]))
        votes = [str(vote).strip().casefold() for vote in row["votes"]]
        if len(votes) != 3 or set(votes) - {"yes", "no"}:
            raise ValueError(f"Expected exactly three binary votes for {clip}")
        vote_counts = Counter(votes)
        if vote_counts["yes"] == vote_counts["no"]:
            raise ValueError(f"Tied row should not be in frozen eligible input: {clip}")
        target = "yes" if vote_counts["yes"] > vote_counts["no"] else "no"
        if int(row["target"]) != int(target == "yes"):
            raise ValueError(f"Stored majority target does not match votes: {clip}")

        clip_uploaders[clip].add(uploader)
        question_clips[question].add(clip)
        uploader_clips[uploader].add(clip)
        uploader_labels[uploader][target] += 1
        class_counts[target] += 1
        vote_patterns["unanimous_" + target if len(set(votes)) == 1 else "2_to_1_" + target] += 1

    if any(len(uploaders) != 1 for uploaders in clip_uploaders.values()):
        raise ValueError("A clip maps to multiple uploader groups")
    uploader_question_rows = Counter()
    for row in rows:
        uploader_question_rows[str(row["uploader"])] += 1

    max_template_clip_count = max(len(clips) for clips in question_clips.values())
    return {
        "scope": "official Clotho-AQA TRAIN eligible rows only; no media or held-out labels",
        "rows": len(rows),
        "unique_audio_assets": len(clip_uploaders),
        "unique_uploader_groups": len(uploader_clips),
        "class_counts": dict(sorted(class_counts.items())),
        "three_vote_patterns": dict(sorted(vote_patterns.items())),
        "disagreement_rows": sum(
            count for key, count in vote_patterns.items() if key.startswith("2_to_1_")
        ),
        "disagreement_rate": sum(
            count for key, count in vote_patterns.items() if key.startswith("2_to_1_")
        )
        / len(rows),
        "uploader_group_size_rows": {
            "min": min(uploader_question_rows.values()),
            "median": sorted(uploader_question_rows.values())[
                (len(uploader_question_rows) - 1) // 2
            ],
            "max": max(uploader_question_rows.values()),
        },
        "uploader_groups_with_both_targets": sum(
            counts["yes"] > 0 and counts["no"] > 0 for counts in uploader_labels.values()
        ),
        "uploader_groups_with_one_target_only": sum(
            counts["yes"] == 0 or counts["no"] == 0 for counts in uploader_labels.values()
        ),
        "normalized_question_templates": len(question_clips),
        "question_template_clip_frequency": {
            "one_clip": sum(len(clips) == 1 for clips in question_clips.values()),
            "two_or_more_clips": sum(len(clips) >= 2 for clips in question_clips.values()),
            "max_clips_for_one_template": max_template_clip_count,
            "max_frequency_templates_count": sum(
                len(clips) == max_template_clip_count for clips in question_clips.values()
            ),
        },
        "question_template_overlap_is_descriptive_only": True,
        "selection_or_filtering_performed": False,
        "target_rule": (
            "retain every frozen eligible row; target is majority of exactly three human votes"
        ),
        "uploader_target_balance_range": {
            "min_yes_share": min(
                counts["yes"] / sum(counts.values()) for counts in uploader_labels.values()
            ),
            "median_yes_share": sorted(
                counts["yes"] / sum(counts.values()) for counts in uploader_labels.values()
            )[(len(uploader_labels) - 1) // 2],
            "max_yes_share": max(
                counts["yes"] / sum(counts.values()) for counts in uploader_labels.values()
            ),
        },
        "input_sha256": None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_json", type=Path)
    parser.add_argument("output_json", type=Path)
    args = parser.parse_args()
    payload = args.input_json.read_bytes()
    result = audit_rows(json.loads(payload))
    result["input_sha256"] = hashlib.sha256(payload).hexdigest()
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
