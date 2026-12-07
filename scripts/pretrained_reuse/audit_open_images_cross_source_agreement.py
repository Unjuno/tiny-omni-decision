"""Compare Open Images TRAIN human-label sources on identical image/class keys."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

RELEVANT_SOURCES = {"verification", "crowdsource-verification"}
REQUIRED_COLUMNS = {"ImageID", "Source", "LabelName", "Confidence"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit(path: Path, expected_sha256: str | None = None) -> dict[str, Any]:
    """Aggregate source agreement without interpreting missing rows as negatives."""
    actual_sha256 = _sha256(path)
    if expected_sha256 and actual_sha256.lower() != expected_sha256.lower():
        raise ValueError("input SHA-256 does not match the pinned receipt")

    source_rows: Counter[str] = Counter()
    crowd: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    inhouse_overlap: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])

    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not REQUIRED_COLUMNS.issubset(reader.fieldnames):
            raise ValueError("label CSV lacks required columns")
        for row in reader:
            source = (row["Source"] or "").strip()
            source_rows[source] += 1
            if source not in RELEVANT_SOURCES:
                continue
            image_id = (row["ImageID"] or "").strip()
            label = (row["LabelName"] or "").strip()
            confidence = (row["Confidence"] or "").strip()
            if not image_id or not label or confidence not in {"0", "1"}:
                raise ValueError("relevant source row has invalid key or non-binary confidence")
            key = (image_id, label)
            if source == "crowdsource-verification":
                crowd[key][int(confidence)] += 1

    # Second pass preserves only the 337k crowd keys rather than all in-house keys.
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            if row["Source"] != "verification":
                continue
            key = (row["ImageID"].strip(), row["LabelName"].strip())
            if key in crowd:
                confidence = row["Confidence"].strip()
                if confidence not in {"0", "1"}:
                    raise ValueError("verification row has non-binary confidence")
                inhouse_overlap[key][int(confidence)] += 1

    matched_keys = crowd.keys() & inhouse_overlap.keys()

    class_counts: dict[str, Counter[str]] = defaultdict(Counter)
    category_counts: Counter[str] = Counter()
    vote_matches = 0
    vote_disagreements = 0
    for image_id, label in matched_keys:
        crowd_counts = crowd[(image_id, label)]
        inhouse_counts = inhouse_overlap[(image_id, label)]
        crowd_values = {i for i, count in enumerate(crowd_counts) if count}
        inhouse_values = {i for i, count in enumerate(inhouse_counts) if count}
        if len(inhouse_values) != 1:
            category = "inhouse_conflict"
        elif len(crowd_values) != 1:
            category = "crowd_conflict"
        elif next(iter(crowd_values)) == next(iter(inhouse_values)):
            category = "unanimous_agreement"
        else:
            category = "unanimous_disagreement"
        category_counts[category] += 1
        class_counts[label][category] += 1
        if len(inhouse_values) == 1:
            inhouse_value = next(iter(inhouse_values))
            vote_matches += crowd_counts[inhouse_value]
            vote_disagreements += crowd_counts[1 - inhouse_value]

    return {
        "input": {"basename": path.name, "bytes": path.stat().st_size, "sha256": actual_sha256},
        "source_row_counts": dict(sorted(source_rows.items())),
        "source_pair_counts": {
            "crowdsource_verification_unique_pairs": len(crowd),
            "verification_pairs_overlapping_crowdsource": len(matched_keys),
        },
        "overlap_pair_outcomes": dict(sorted(category_counts.items())),
        "crowd_votes_against_unambiguous_inhouse": {
            "agree": vote_matches,
            "disagree": vote_disagreements,
            "total": vote_matches + vote_disagreements,
        },
        "per_class": {
            label: dict(sorted(counts.items())) for label, counts in sorted(class_counts.items())
        },
        "interpretation_limit": (
            "Source tags identify in-house versus Crowdsource-app origin; they do not prove "
            "independent raters, exhaustive negatives, or image-level task quality. "
            "Unlisted image/class pairs were not treated as negative."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True)
    args = parser.parse_args()
    result = audit(args.labels, args.expected_sha256)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
