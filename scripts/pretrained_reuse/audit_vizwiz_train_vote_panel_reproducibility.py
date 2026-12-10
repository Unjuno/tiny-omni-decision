"""Estimate answerability-label reproducibility under a 5/5 vote split."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

PINNED_VOTE_SUMMARY_SHA256 = "804552f2a86a8bd13762935e68bf82e7d3c234cbbcaa9ac0fe310cc3f754c64d"
PINNED_TRAIN_JSONL_SHA256 = "7526cfeec4dd6c35ffec18816a421ea1ecb1fb12a6ca364c5b97834fc6230738"
PINNED_SPLIT_MANIFEST_SHA256 = "86d065c347e0d1db4f6c093f118d90205c41a05806b192e1a7ff5fc6b8a7964f"
VOTE_GROUPS = 5
TOTAL_VOTES = 10


def _panel_disagreement_count(unanswerable_votes: int) -> int:
    """Count 5-vote panel allocations whose strict majorities disagree."""
    if not isinstance(unanswerable_votes, int) or not 0 <= unanswerable_votes <= TOTAL_VOTES:
        raise ValueError("unanswerable vote count must be an integer from 0 to 10")

    total_allocations = math.comb(TOTAL_VOTES, VOTE_GROUPS)
    disagreement_allocations = 0
    lowest_panel_count = max(0, VOTE_GROUPS - (TOTAL_VOTES - unanswerable_votes))
    highest_panel_count = min(VOTE_GROUPS, unanswerable_votes)
    for panel_unanswerable in range(lowest_panel_count, highest_panel_count + 1):
        other_unanswerable = unanswerable_votes - panel_unanswerable
        ways = math.comb(unanswerable_votes, panel_unanswerable) * math.comb(
            TOTAL_VOTES - unanswerable_votes,
            VOTE_GROUPS - panel_unanswerable,
        )
        panel_a_majority = panel_unanswerable > VOTE_GROUPS / 2
        panel_b_majority = other_unanswerable > VOTE_GROUPS / 2
        if panel_a_majority != panel_b_majority:
            disagreement_allocations += ways

    if disagreement_allocations > total_allocations:
        raise AssertionError("panel disagreement count exceeds all allocations")
    return disagreement_allocations


def summarize_vote_panels(vote_summary: dict[str, Any]) -> dict[str, Any]:
    """Summarize all 252 balanced vote splits per TRAIN row and task stratum."""
    if vote_summary.get("train_jsonl_sha256") != PINNED_TRAIN_JSONL_SHA256:
        raise ValueError("vote summary references an unexpected TRAIN split")
    if vote_summary.get("split_manifest_sha256") != PINNED_SPLIT_MANIFEST_SHA256:
        raise ValueError("vote summary references an unexpected split manifest")
    scope = vote_summary.get("scope", {})
    if scope.get("train_split_only") is not True:
        raise ValueError("vote summary must be TRAIN-only")
    if any(
        scope.get(key) is not False
        for key in (
            "publisher_validation_or_test_loaded",
            "media_pixels_loaded",
            "model_predictions_loaded",
            "labels_changed_or_rows_removed",
        )
    ):
        raise ValueError("vote summary exceeds the allowed TRAIN-only scope")

    strata = vote_summary.get("by_answer_type_and_publisher_label")
    if not isinstance(strata, dict) or not strata:
        raise ValueError("vote summary has no answer-type strata")

    allocations_per_row = math.comb(TOTAL_VOTES, VOTE_GROUPS)
    output_strata: dict[str, dict[str, Any]] = {}
    combined_histogram: Counter[int] = Counter()
    total_rows = 0
    total_disagreements = 0
    for name, stratum in sorted(strata.items()):
        histogram = stratum.get("unanswerable_vote_count_histogram")
        rows = stratum.get("rows")
        if not isinstance(rows, int) or rows < 0 or not isinstance(histogram, dict):
            raise ValueError("invalid vote histogram stratum")
        counts = {count: histogram.get(str(count), 0) for count in range(TOTAL_VOTES + 1)}
        if any(not isinstance(value, int) or value < 0 for value in counts.values()):
            raise ValueError("vote histogram counts must be nonnegative integers")
        if sum(counts.values()) != rows:
            raise ValueError("vote histogram row count mismatch")
        disagreements = sum(
            count * _panel_disagreement_count(votes) for votes, count in counts.items()
        )
        denominator = rows * allocations_per_row
        output_strata[name] = {
            "rows": rows,
            "disagreeing_panel_assignments": disagreements,
            "all_panel_assignments": denominator,
            "panel_majority_disagreement_rate": (
                disagreements / denominator if denominator else None
            ),
        }
        combined_histogram.update(counts)
        total_rows += rows
        total_disagreements += disagreements

    if total_rows != vote_summary.get("rows"):
        raise ValueError("strata do not sum to the TRAIN summary row count")
    denominator = total_rows * allocations_per_row
    return {
        "schema_version": 1,
        "id": "vizwiz-train-vote-panel-reproducibility-20261210",
        "status": "TRAIN_ONLY_ANNOTATION_STABILITY_DIAGNOSTIC",
        "source": {
            "train_jsonl_sha256": PINNED_TRAIN_JSONL_SHA256,
            "split_manifest_sha256": PINNED_SPLIT_MANIFEST_SHA256,
            "vote_summary_sha256": PINNED_VOTE_SUMMARY_SHA256,
        },
        "method": {
            "total_votes_per_row": TOTAL_VOTES,
            "votes_per_panel": VOTE_GROUPS,
            "panel_assignments_per_row": allocations_per_row,
            "majority_rule": "strict majority; a 3/2 split decides each five-vote panel",
            "calculation": "exact enumeration from aggregate vote-count histograms",
        },
        "scope": {
            "train_split_only": True,
            "publisher_validation_or_test_loaded": False,
            "media_pixels_loaded": False,
            "model_loaded_or_evaluated": False,
            "labels_changed_or_rows_removed": False,
            "raw_text_or_ids_emitted": False,
        },
        "rows": total_rows,
        "all_rows": {
            "disagreeing_panel_assignments": total_disagreements,
            "all_panel_assignments": denominator,
            "panel_majority_disagreement_rate": total_disagreements / denominator,
        },
        "by_answer_type_and_publisher_label": output_strata,
        "interpretation_limit": (
            "This is a conditional stability diagnostic obtained by repartitioning the same "
            "ten recorded votes. It is not independent expert adjudication, a model accuracy "
            "ceiling, or a reason to change labels or remove examples."
        ),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vote-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    input_hash = _sha256(args.vote_summary)
    if input_hash != PINNED_VOTE_SUMMARY_SHA256:
        raise ValueError("vote summary SHA-256 does not match the frozen receipt")
    vote_summary = json.loads(args.vote_summary.read_text(encoding="utf-8"))
    result = summarize_vote_panels(vote_summary)
    result["source"]["vote_summary_sha256"] = input_hash
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
