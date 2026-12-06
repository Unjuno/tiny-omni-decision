from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

VISIBILITY_LABELS = ("clear", "limited", "no_clear_face", "no_clear_person")


def summarize_visibility(review: dict[str, Any], preflight: dict[str, Any]) -> dict[str, Any]:
    """Group existing sparse visual-review counts by AMI scenario prefix.

    This is a descriptive data-quality summary only. It does not validate speech
    identity, AV synchronization, or model quality, and must not select examples.
    """
    meetings = preflight.get("meetings")
    counts_by_meeting = review.get("counts_by_meeting")
    if not isinstance(meetings, dict) or not isinstance(counts_by_meeting, dict):
        raise ValueError("expected meetings and counts_by_meeting objects")

    missing = sorted(set(counts_by_meeting) - set(meetings))
    if missing:
        raise ValueError(f"review meetings missing from preflight: {missing}")

    by_source: dict[str, Counter[str]] = defaultdict(Counter)
    by_parent: dict[str, Counter[str]] = defaultdict(Counter)
    for meeting, raw_counts in counts_by_meeting.items():
        parent_set = meetings[meeting].get("parent_set")
        partition = meetings[meeting].get("partition")
        if not isinstance(parent_set, str) or not parent_set:
            raise ValueError(f"missing parent_set for {meeting}")
        if not isinstance(partition, str) or not partition:
            raise ValueError(f"missing partition for {meeting}")
        if not isinstance(raw_counts, dict):
            raise ValueError(f"invalid visibility counts for {meeting}")
        unknown = set(raw_counts) - set(VISIBILITY_LABELS)
        if unknown:
            raise ValueError(f"unknown visibility labels for {meeting}: {sorted(unknown)}")
        source = parent_set.rstrip("0123456789")
        if not source:
            raise ValueError(f"cannot infer source prefix from {parent_set}")
        for label in VISIBILITY_LABELS:
            count = raw_counts.get(label, 0)
            if not isinstance(count, int) or count < 0:
                raise ValueError(f"invalid count for {meeting}/{label}")
            by_source[source][label] += count
            by_parent[parent_set][label] += count

    def pack(counts: Counter[str]) -> dict[str, int | float]:
        total = sum(counts.values())
        clear = counts["clear"]
        return {
            **{label: counts[label] for label in VISIBILITY_LABELS},
            "total": total,
            "clear_fraction": clear / total if total else 0.0,
            "nonclear_fraction": (total - clear) / total if total else 0.0,
        }

    return {
        "review_date": review.get("review_date"),
        "review_scope": review.get("review_scope"),
        "reviewer": review.get("reviewer"),
        "reviewed_meetings": len(counts_by_meeting),
        "groups_by_source": {
            source: {
                "parent_set_count": sum(
                    1 for parent in by_parent if parent.startswith(source)
                ),
                **pack(counts),
            }
            for source, counts in sorted(by_source.items())
        },
        "by_parent_set": {
            parent: pack(counts) for parent, counts in sorted(by_parent.items())
        },
        "limitations": [
            "single reviewer and three sparse frames per candidate interval",
            "visibility labels do not establish who spoke or AV synchronization",
            (
                "counts_by_source are descriptive; they are not a sample filter "
                "or model-selection signal"
            ),
        ],
    }


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-json", required=True, type=Path)
    parser.add_argument("--preflight-json", required=True, nargs="+", type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    args = parser.parse_args()
    if args.output_json.exists():
        raise FileExistsError(f"refusing to overwrite {args.output_json}")
    review = json.loads(args.review_json.read_text(encoding="utf-8"))
    preflight_meetings: dict[str, Any] = {}
    for path in args.preflight_json:
        current = json.loads(path.read_text(encoding="utf-8"))
        meetings = current.get("meetings")
        if meetings is None and isinstance(current.get("meeting"), str):
            meeting = current["meeting"]
            meetings = {
                meeting: {
                    "parent_set": current.get("parent_set"),
                    "partition": current.get("split"),
                }
            }
        if not isinstance(meetings, dict):
            raise ValueError(f"missing meetings object in {path}")
        overlap = set(preflight_meetings) & set(meetings)
        for meeting in overlap:
            if preflight_meetings[meeting] != meetings[meeting]:
                raise ValueError(f"conflicting preflight metadata for {meeting}")
        preflight_meetings.update(meetings)
    preflight = {"meetings": preflight_meetings}
    result = summarize_visibility(review, preflight)
    result["input_sha256"] = {
        "review_json": sha256_file(args.review_json),
        "preflight_json": {
            str(path): sha256_file(path) for path in args.preflight_json
        },
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
